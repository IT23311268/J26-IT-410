"""Deterministic bounded incoming-neighbor sampling and optional PyG loaders.

Sampling operates on the already audited message graph. It never performs
negative sampling and never adds supervision edges to that graph.
"""


def assert_supervision_disjoint(data, relation, pairs):
    """Reject a supervised fact or its known reverse in message passing."""
    protected = set(map(tuple, pairs.t().tolist()))
    source, name, target = relation
    family = {name}
    if name == "cites":
        family.update({"cites_background", "cites_method", "cites_result"})
    reverses = {
        "rev_" + name,
        "reverse_" + name,
        {
            "cites": "cited_by",
            "authored_by": "author_of",
            "associated_with_topic": "associated_with_paper",
        }.get(name, "rev_" + name),
    }
    for edge in data.edge_types:
        direct = edge[0] == source and edge[2] == target and edge[1] in family
        reverse = edge[0] == target and edge[2] == source and edge[1] in reverses
        if direct or reverse:
            observed = set(map(tuple, data[edge].edge_index.t().tolist()))
            if reverse:
                observed = {(b, a) for a, b in observed}
            if protected & observed:
                raise ValueError("supervision edge remains in message passing (or reverse)")


class NeighborIndex:
    """CPU incoming adjacency, built once per batch iterator, O(E log E)."""

    def __init__(self, data):
        import torch

        self.entries = {}
        for relation in data.edge_types:
            index = data[relation].edge_index
            if index.device.type != "cpu":
                raise ValueError("sampling graph must remain on CPU before batch transfer")
            order = torch.argsort(index[1], stable=True)
            counts = torch.bincount(index[1], minlength=data[relation[2]].num_nodes)
            pointer = torch.cat([counts.new_zeros(1), counts.cumsum(0)])
            self.entries[relation] = (order, pointer)


def _fanout(config, relation):
    values = config.per_relation_fanout
    selected = values.get("__".join(relation), values.get(relation[1], config.fanout))
    selected = (selected,) if isinstance(selected, int) else tuple(selected)
    if not selected or any(value < 0 for value in selected):
        raise ValueError("bounded sampling fanout must be finite nonnegative integers")
    return selected


def sample_subgraph(data, seeds, config, seed, *, index=None):
    """Return (batch, global node indices), preserving only sampled edges.

    Unlike an induced subgraph, dense edges among selected nodes cannot defeat
    fanout limits. Hard caps raise an actionable error rather than silently
    changing the objective or dropping supervision endpoints.
    """
    import copy
    import random

    import torch
    from torch_geometric.data import HeteroData

    rng = random.Random(seed)
    adjacency = index or NeighborIndex(data)
    selected = {kind: set() for kind in data.node_types}
    for kind, ids in seeds.items():
        if kind not in selected:
            raise ValueError("unknown seed node type")
        selected[kind].update(int(value) for value in ids)
        if any(value < 0 or value >= data[kind].num_nodes for value in selected[kind]):
            raise ValueError("sampling seed node index out of bounds")
    total = sum(map(len, selected.values()))
    if total > config.max_batch_nodes:
        raise ValueError("supervision seeds exceed max_batch_nodes; reduce batch size")
    frontier = {kind: set(values) for kind, values in selected.items()}
    selected_edges = {relation: set() for relation in data.edge_types}
    fanouts = {relation: _fanout(config, relation) for relation in data.edge_types}
    hops = max((len(values) for values in fanouts.values()), default=len(config.fanout))
    edge_total = 0
    for hop in range(hops):
        following = {kind: set() for kind in data.node_types}
        for relation in sorted(data.edge_types):
            source_kind, _, target_kind = relation
            values = fanouts[relation]
            width = values[hop] if hop < len(values) else 0
            if not width:
                continue
            order, pointer = adjacency.entries[relation]
            source_index = data[relation].edge_index[0]
            for target in sorted(frontier[target_kind]):
                start, end = int(pointer[target]), int(pointer[target + 1])
                size = end - start
                offsets = (
                    range(start, end) if size <= width else rng.sample(range(start, end), width)
                )
                for position in sorted(offsets):
                    edge_id = int(order[position])
                    source = int(source_index[edge_id])
                    if edge_id not in selected_edges[relation]:
                        edge_total += 1
                        if edge_total > config.max_batch_edges:
                            raise ValueError(
                                "sample exceeds max_batch_edges; reduce fanout/batch size"
                            )
                        selected_edges[relation].add(edge_id)
                    if source not in selected[source_kind]:
                        total += 1
                        if total > config.max_batch_nodes:
                            raise ValueError(
                                "sample exceeds max_batch_nodes; reduce fanout/batch size"
                            )
                        selected[source_kind].add(source)
                        following[source_kind].add(source)
        frontier = following
        if not any(frontier.values()):
            break
    nodes = {
        kind: torch.tensor(sorted(values), dtype=torch.long) for kind, values in selected.items()
    }
    batch = HeteroData()
    for name, value in data._global_store.items():
        batch[name] = copy.deepcopy(value)
    maps = {kind: {old: new for new, old in enumerate(ids.tolist())} for kind, ids in nodes.items()}
    for kind in data.node_types:
        batch[kind].num_nodes = len(nodes[kind])
        for name, value in data[kind].items():
            if name == "num_nodes":
                continue
            if (
                isinstance(value, torch.Tensor)
                and value.ndim
                and len(value) == data[kind].num_nodes
            ):
                batch[kind][name] = value[nodes[kind]]
            else:
                batch[kind][name] = copy.deepcopy(value)
        batch[kind].n_id = nodes[kind]
        if "original_index" not in batch[kind]:
            batch[kind].original_index = nodes[kind].clone()
    for relation in data.edge_types:
        ids = torch.tensor(sorted(selected_edges[relation]), dtype=torch.long)
        old_index = data[relation].edge_index[:, ids]
        batch[relation].edge_index = torch.tensor(
            [
                [maps[relation[0]][int(i)] for i in old_index[0]],
                [maps[relation[2]][int(i)] for i in old_index[1]],
            ],
            dtype=torch.long,
        )
        for name, value in data[relation].items():
            if name == "edge_index":
                continue
            if (
                isinstance(value, torch.Tensor)
                and value.ndim
                and len(value) == data[relation].num_edges
            ):
                batch[relation][name] = value[ids]
            else:
                batch[relation][name] = copy.deepcopy(value)
        batch[relation].e_id = ids
    return batch, nodes


def _worker_seed(worker_id):
    import random

    import numpy as np
    import torch

    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def link_batches(data, relation, pairs, labels, config, seed, shuffle=False):
    """Yield (HeteroData, local [2,N] pairs, labels) without target edges."""
    import torch

    if pairs.ndim != 2 or pairs.shape[0] != 2 or labels.shape != (pairs.shape[1],):
        raise ValueError("supervision pairs and labels are misaligned")
    assert_supervision_disjoint(data, relation, pairs)
    generator = torch.Generator().manual_seed(seed)
    if config.sampler == "pyg":
        import torch_geometric.typing as typing
        from torch_geometric.loader import LinkNeighborLoader

        if not (typing.WITH_PYG_LIB or typing.WITH_TORCH_SPARSE):
            raise RuntimeError(
                "PyG neighbor sampling needs pyg-lib or torch-sparse; use sampler=bounded"
            )
        fanout = {edge: list(_fanout(config, edge)) for edge in data.edge_types}
        loader = LinkNeighborLoader(
            data,
            num_neighbors=fanout,
            edge_label_index=(relation, pairs),
            edge_label=labels,
            batch_size=config.batch_size,
            shuffle=shuffle,
            neg_sampling=None,
            num_workers=config.num_workers,
            pin_memory=config.pin_memory,
            generator=generator,
            worker_init_fn=_worker_seed,
        )
        for batch in loader:
            if batch.num_nodes > config.max_batch_nodes or batch.num_edges > config.max_batch_edges:
                raise ValueError("PyG sampled batch exceeds configured memory caps")
            batch_pairs = batch[relation].edge_label_index
            assert_supervision_disjoint(batch, relation, batch_pairs)
            yield batch, batch_pairs, batch[relation].edge_label
        return
    if config.sampler not in {"bounded", "full"}:
        raise ValueError("unknown sampling backend")
    if config.num_workers and config.sampler == "bounded":
        raise ValueError("portable bounded sampling is single-process; set num_workers=0")
    if config.sampler == "full":
        if data.num_nodes > config.max_batch_nodes or data.num_edges > config.max_batch_edges:
            raise ValueError("full graph exceeds memory caps; use bounded sampling")
    order = (
        torch.randperm(pairs.shape[1], generator=generator)
        if shuffle
        else torch.arange(pairs.shape[1])
    )
    adjacency = NeighborIndex(data) if config.sampler == "bounded" else None
    for batch_no, start in enumerate(range(0, len(order), config.batch_size)):
        ids = order[start : start + config.batch_size]
        chosen = pairs[:, ids]
        if config.sampler == "full":
            yield data.clone(), chosen, labels[ids]
            continue
        seeds = {relation[0]: set(chosen[0].tolist())}
        seeds.setdefault(relation[2], set()).update(chosen[1].tolist())
        batch, nodes = sample_subgraph(data, seeds, config, seed + batch_no, index=adjacency)
        local = torch.stack(
            [
                torch.searchsorted(nodes[relation[0]], chosen[0]),
                torch.searchsorted(nodes[relation[2]], chosen[1]),
            ]
        )
        assert_supervision_disjoint(batch, relation, local)
        if config.pin_memory and torch.cuda.is_available():
            batch = batch.pin_memory()
            local = local.pin_memory()
        yield batch, local, labels[ids]


def node_batches(data, kind, config, seed):
    """Yield batches for bounded embedding export, including isolated nodes.

    Returns (batch, local seed indices, original graph indices). Representations
    depend on the recorded fanout and deterministic export seed.
    """
    import torch

    if kind not in data.node_types:
        raise ValueError("unknown export node type")
    adjacency = NeighborIndex(data)
    for start in range(0, data[kind].num_nodes, config.batch_size):
        global_ids = torch.arange(start, min(start + config.batch_size, data[kind].num_nodes))
        batch, nodes = sample_subgraph(
            data, {kind: global_ids.tolist()}, config, seed + start, index=adjacency
        )
        yield batch, torch.searchsorted(nodes[kind], global_ids), global_ids
