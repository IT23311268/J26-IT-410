"""Lazy PyG models with explicit type projections and citation-evidence adapters.

Importing this module never imports a scientific backend. The public constructor
returns a torch Module; checkpoints use its state_dict, never Python pickles.
"""


def GraphLinkModel(data, config, target_relation):
    """Construct HGT, R-GCN or a paper-citation-only GraphSAGE encoder.

    HGTConv itself does not consume edge attributes. Intent awareness is provided
    by a separate, trained residual message adapter on observed citation edges.
    Attention extraction and causal interpretations are not supported.
    """
    import torch
    from torch import nn
    from torch.nn import functional as F
    from torch_geometric.nn import HGTConv, RGCNConv, SAGEConv

    kinds = tuple(sorted(data.node_types))
    relations = tuple(sorted(data.edge_types))
    hidden = config.hidden_dim
    strategy = config.intent_strategy
    if strategy not in {"none", "edge_features", "relation_channels"}:
        raise ValueError("unsupported citation intent strategy")
    if config.missing_features == "node_embedding" and config.inductive:
        raise ValueError("per-node lookup embeddings have no unseen-node inductive strategy")
    if hidden % config.num_heads:
        raise ValueError("hidden dimension must be divisible by attention heads")
    if config.num_layers < 2:
        raise ValueError("graph encoders require at least two layers")
    if target_relation[0] not in kinds or target_relation[2] not in kinds:
        raise ValueError("decoder node types absent from graph")

    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.node_types = kinds
            self.edge_types = relations
            self.node_type_ids = {kind: i for i, kind in enumerate(kinds)}
            self.relation_type_ids = {edge: i for i, edge in enumerate(relations)}
            self.target_relation = tuple(target_relation)
            self.config = config
            self.input_dimensions = {}
            self.projections = nn.ModuleDict()
            self.tokens = nn.ParameterDict()
            self.lookups = nn.ModuleDict()
            self.lookup_ids = {}
            for kind in kinds:
                key = str(self.node_type_ids[kind])
                storage = data[kind]
                x = storage.get("x")
                dim = x.shape[1] if x is not None and x.ndim == 2 else 0
                if x is not None and (x.ndim != 2 or x.shape[0] != storage.num_nodes):
                    raise ValueError("node input feature rows are misaligned")
                if x is not None and not torch.isfinite(x).all():
                    raise ValueError("non-finite input features")
                self.input_dimensions[kind] = dim
                extra = 3 if kind == "paper" and config.include_year else 1
                self.projections[key] = nn.Linear(dim + extra, hidden)
                self.tokens[key] = nn.Parameter(torch.zeros(hidden))
                nn.init.normal_(self.tokens[key], std=0.02)
                if config.missing_features == "node_embedding":
                    ids = storage.get("original_index", torch.arange(storage.num_nodes))
                    if ids.numel() and (ids.min() < 0 or len(ids.unique()) != len(ids)):
                        raise ValueError("lookup indices must be unique and nonnegative")
                    # Compact lookup preserves global IDs without allocating max(ID) rows.
                    ordered = ids.sort().values.long()
                    self.register_buffer("lookup_ids_" + key, ordered)
                    self.lookups[key] = nn.Embedding(max(1, len(ids)), hidden)
            self.norms = nn.ModuleList(
                [
                    nn.ModuleDict({str(i): nn.LayerNorm(hidden) for i in range(len(kinds))})
                    for _ in range(config.num_layers)
                ]
            )
            self.convs = nn.ModuleList()
            for _ in range(config.num_layers):
                if config.model == "hgt":
                    conv = (
                        HGTConv(
                            hidden, hidden, (list(kinds), list(relations)), heads=config.num_heads
                        )
                        if relations
                        else nn.Identity()
                    )
                elif config.model == "rgcn":
                    conv = RGCNConv(
                        hidden,
                        hidden,
                        max(1, len(relations)),
                        num_bases=min(config.num_bases, max(1, len(relations))),
                    )
                elif config.model == "graphsage":
                    conv = SAGEConv(hidden, hidden)
                else:
                    raise ValueError("unknown GNN architecture")
                self.convs.append(conv)
            self.intent_network = nn.Sequential(
                nn.Linear(hidden + 9, hidden), nn.GELU(), nn.Linear(hidden, hidden)
            )
            self.intent_channels = nn.ModuleList(
                [nn.Linear(hidden, hidden, bias=False) for _ in range(5)]
            )
            self.intent_context = nn.Linear(6, hidden, bias=False)
            self.bilinear = nn.Bilinear(hidden, hidden, 1)
            decode_relations = sorted(set(relations) | {tuple(target_relation)})
            self.decoder_relations = {key: str(i) for i, key in enumerate(decode_relations)}
            self.relation_bilinear = nn.ModuleDict(
                {key: nn.Bilinear(hidden, hidden, 1) for key in self.decoder_relations.values()}
            )
            self.mlp = nn.Sequential(nn.Linear(hidden * 4, hidden), nn.GELU(), nn.Linear(hidden, 1))
            self.information_policy = (
                "paper citation projection; author/topic relation semantics excluded"
                if config.model == "graphsage"
                else "typed heterogeneous relations"
            )
            self.intent_policy = strategy + ": observed message-passing citations only"

        def project(self, graph):
            output = {}
            for kind in self.node_types:
                key = str(self.node_type_ids[kind])
                storage = graph[kind]
                n = storage.num_nodes
                dim = self.input_dimensions[kind]
                reference = self.tokens[key]
                x = storage.get("x")
                if x is None:
                    if dim:
                        raise ValueError("expected node features are absent")
                    x = reference.new_zeros((n, 0))
                if x.ndim != 2 or x.shape != (n, dim) or not torch.isfinite(x).all():
                    raise ValueError("feature dimension/alignment/non-finite input mismatch")
                x = x.to(dtype=reference.dtype)
                observed = storage.get("has_embedding") if kind == "paper" else None
                if observed is None:
                    observed = torch.full((n,), dim > 0, dtype=torch.bool, device=x.device)
                if observed.shape != (n,) or observed.dtype != torch.bool:
                    raise ValueError("missing-feature mask must align with nodes")
                clean = x * observed[:, None].to(x.dtype)
                pieces = [clean, observed[:, None].to(x.dtype)]
                if kind == "paper" and config.include_year:
                    year = storage.get("publication_year", x.new_zeros(n))
                    year_mask = storage.get(
                        "has_publication_year", torch.zeros(n, dtype=torch.bool, device=x.device)
                    )
                    if year.shape != (n,) or year_mask.shape != (n,):
                        raise ValueError("publication year features are misaligned")
                    # Fixed unit conversion; no fitted future-derived normalization.
                    scaled = torch.where(year_mask, (year - 2000) / 100, 0)
                    pieces.extend([scaled[:, None], year_mask[:, None].to(x.dtype)])
                base = self.projections[key](torch.cat(pieces, dim=1))
                missing = ~observed
                if config.missing_features == "node_embedding":
                    ids = storage.get("original_index")
                    if ids is None:
                        raise ValueError("lookup inference requires original_index")
                    known = getattr(self, "lookup_ids_" + key)
                    positions = torch.searchsorted(known, ids)
                    if len(ids) and (
                        not len(known)
                        or (positions >= len(known)).any()
                        or not torch.equal(known[positions], ids)
                    ):
                        raise ValueError("unseen node ID has no trained lookup embedding")
                    token = self.lookups[key](positions)
                else:
                    token = self.tokens[key].expand(n, -1)
                output[kind] = base + missing[:, None] * token
            return output

        def intent_messages(self, z, graph):
            result = {kind: value.new_zeros(value.shape) for kind, value in z.items()}
            if strategy == "none":
                return result
            edge_type = ("paper", "cites", "paper")
            if edge_type not in graph.edge_types or not graph[edge_type].edge_index.numel():
                return result
            storage = graph[edge_type]
            source, target = storage.edge_index
            count = len(source)
            attrs = storage.get("edge_attr")
            missing = storage.get("missing_intent")
            if attrs is None or missing is None:
                raise ValueError("citation-intent adapter requires attributes and missing mask")
            if attrs.ndim != 2 or attrs.shape[0] != count or attrs.shape[1] < 4:
                raise ValueError("citation-intent attribute alignment mismatch")
            if missing.shape != (count,) or missing.dtype != torch.bool:
                raise ValueError("citation-intent missing mask mismatch")
            if not torch.isfinite(attrs).all():
                raise ValueError("non-finite citation-intent evidence")
            present = ~missing
            probabilities = attrs[:, :3] * present[:, None]
            if (
                (probabilities < 0).any()
                or (probabilities > 1).any()
                or not torch.allclose(
                    probabilities[present].sum(1), attrs.new_ones(int(present.sum())), atol=1e-5
                )
            ):
                raise ValueError("invalid citation-intent probability vector")
            if (attrs[:, 3] < 0).any():
                raise ValueError("citation-context counts must be nonnegative")
            context = torch.log1p(attrs[:, 3]) * present
            quality = storage.get("intent_quality", attrs.new_zeros(count))
            calibrated = storage.get("intent_calibrated", attrs.new_zeros(count))
            quality_known = attrs.new_full((count,), float("intent_quality" in storage))
            calibration_known = attrs.new_full((count,), float("intent_calibrated" in storage))
            extras = torch.stack(
                [
                    context,
                    missing.to(attrs.dtype),
                    quality * present,
                    quality_known * present,
                    calibrated * present,
                    calibration_known * present,
                ],
                1,
            )
            if not torch.isfinite(extras).all():
                raise ValueError("non-finite intent quality/calibration metadata")
            if strategy == "edge_features":
                messages = self.intent_network(
                    torch.cat([z["paper"][source], probabilities, extras], dim=1)
                )
            else:
                confidence = probabilities.max(1).values
                weights = torch.cat(
                    [
                        probabilities * confidence[:, None],
                        (present * (1 - confidence))[:, None],
                        missing[:, None],
                    ],
                    dim=1,
                )
                channels = torch.stack(
                    [layer(z["paper"][source]) for layer in self.intent_channels], dim=1
                )
                messages = (channels * weights[:, :, None]).sum(1) + self.intent_context(extras)
            target_count = z["paper"].shape[0]
            sums = z["paper"].new_zeros((target_count, hidden))
            sums.index_add_(0, target, messages)
            degrees = torch.bincount(target, minlength=target_count).clamp_min(1)
            result["paper"] = sums / degrees[:, None]
            return result

        def forward(self, graph):
            z = self.project(graph)
            for layer_no, conv in enumerate(self.convs):
                if config.model == "hgt":
                    indices = {key: graph[key].edge_index for key in self.edge_types}
                    update = conv(z, indices) if self.edge_types else {}
                elif config.model == "rgcn":
                    offsets, position = {}, 0
                    for kind in self.node_types:
                        offsets[kind] = position
                        position += len(z[kind])
                    index_parts, edge_parts = [], []
                    for key, relation_id in self.relation_type_ids.items():
                        index = graph[key].edge_index.clone()
                        index[0] += offsets[key[0]]
                        index[1] += offsets[key[2]]
                        index_parts.append(index)
                        edge_parts.append(
                            torch.full(
                                (index.shape[1],),
                                relation_id,
                                device=index.device,
                                dtype=torch.long,
                            )
                        )
                    matrix = torch.cat([z[kind] for kind in self.node_types])
                    index = (
                        torch.cat(index_parts, 1)
                        if index_parts
                        else torch.empty((2, 0), dtype=torch.long, device=matrix.device)
                    )
                    types = (
                        torch.cat(edge_parts)
                        if edge_parts
                        else torch.empty((0,), dtype=torch.long, device=matrix.device)
                    )
                    combined = conv(matrix, index, types)
                    update = {
                        kind: combined[offsets[kind] : offsets[kind] + len(z[kind])]
                        for kind in self.node_types
                    }
                else:
                    citation = ("paper", "cites", "paper")
                    index = (
                        graph[citation].edge_index
                        if citation in graph.edge_types
                        else (torch.empty((2, 0), dtype=torch.long, device=z["paper"].device))
                    )
                    update = {"paper": conv(z["paper"], index)}
                evidence = self.intent_messages(z, graph)
                next_z = {}
                for kind in self.node_types:
                    message = update.get(kind)
                    value = z[kind] + evidence[kind]
                    if message is not None:
                        value = value + message
                    norm = self.norms[layer_no][str(self.node_type_ids[kind])]
                    next_z[kind] = F.dropout(
                        F.gelu(norm(value)), p=config.dropout, training=self.training
                    )
                z = next_z
            return z

        def score(self, z, pairs, relation=None):
            relation = tuple(relation or self.target_relation)
            if pairs.ndim != 2 or pairs.shape[0] != 2 or pairs.dtype != torch.long:
                raise ValueError("decoder pairs must be int64 [2,N]")
            left, right = z[relation[0]][pairs[0]], z[relation[2]][pairs[1]]
            if config.decoder == "dot":
                return (left * right).sum(-1)
            if config.decoder == "bilinear":
                return self.bilinear(left, right).squeeze(-1)
            if config.decoder == "relation_bilinear":
                if relation not in self.decoder_relations:
                    raise ValueError("decoder relation was not present at initialization")
                return self.relation_bilinear[self.decoder_relations[relation]](
                    left, right
                ).squeeze(-1)
            if config.decoder == "mlp":
                return self.mlp(
                    torch.cat([left, right, left * right, torch.abs(left - right)], -1)
                ).squeeze(-1)
            raise ValueError("unknown decoder")

    return Encoder()
