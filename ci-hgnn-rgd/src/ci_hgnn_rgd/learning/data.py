"""Verified Stage 06 adapters and disjoint, evidence-aware learning datasets.

Heavy backends are imported only when an operation is requested. Candidate
labels are sampled observed/non-observed relationships, never research gaps.
"""

from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
from itertools import accumulate
from random import Random
from pathlib import Path
from typing import Any

from ..data.provenance import file_sha256
from ..data.temporal_integrity import assess_temporal, parse_cutoff
from ..graph.inputs import document, rows
from ..pipeline import fingerprint

EXPLORATORY = "EXPLORATORY_NO_TEMPORAL_CLAIM"
STRICT = "STRICT_POINT_IN_TIME"
TASKS = {
    "citation_link_prediction": ("paper", "cites", "paper"),
    "verified_topic_prediction": ("paper", "investigates_topic", "topic"),
    "authorship_reconstruction": ("paper", "authored_by", "author"),
}


@dataclass
class GraphBundle:
    data: Any
    path: Path
    manifest: dict
    feature_manifest: dict
    node_records: dict
    edge_records: dict


@dataclass
class PreparedExperiment:
    data: Any
    relation: tuple[str, str, str]
    splits: dict
    manifest: dict
    negative_manifest: dict
    audit: dict


def _verify_manifests(path, manifest, data):
    """Cross-check independently published Stage 06 audit and tensor contracts."""
    required = {
        "reports/graph_schema.json",
        "manifests/feature_manifest.json",
        "manifests/provenance_manifest.json",
        "manifests/temporal_manifest.json",
        "tensors/heterodata.json",
        "tensors/heterodata.safetensors",
        *(f"nodes/{kind}.parquet" for kind in data.node_types),
        *(f"mappings/{kind}_index.parquet" for kind in data.node_types),
        *(f"edges/{rel}.parquet" for _, rel, _ in data.edge_types),
    }
    if "investigates_topic" in {k[1] for k in data.edge_types}:
        required.add("evidence/paper_topic_evidence.parquet")
    if required.difference(manifest["artifact_checksums"]):
        raise ValueError("required Stage 06 artifact checksum missing")
    temporal = document(path / "manifests/temporal_manifest.json")
    if (
        data.snapshot_id != manifest.get("snapshot_id")
        or temporal.get("official_splits_modified") is not False
        or any(temporal.get(k) != manifest.get(k) for k in ("snapshot_id", "policy", "cutoff"))
    ):
        raise ValueError("Stage 06 temporal manifest/snapshot mismatch")
    provenance = document(path / "manifests/provenance_manifest.json")
    if (
        provenance.get("status") != "PASSED"
        or provenance.get("all_nodes_and_edges_have_source_provenance") is not True
        or provenance.get("source_checksums") != manifest["input_checksums"]
    ):
        raise ValueError("Stage 06 provenance manifest mismatch")
    stats = manifest["statistics"]
    for derived, name in (
        (False, "scholarly_edge_counts"),
        (True, "derived_message_passing_edge_counts"),
    ):
        counts = {
            key[1]: data[key].edge_index.shape[1]
            for key in data.edge_types
            if (key[1] in manifest.get("reverse_relations", {})) == derived
        }
        if counts != stats.get(name):
            raise ValueError("manifest edge count mismatch")
    features = document(path / "manifests/feature_manifest.json")
    if features.get("edge_attribute_columns") != [
        "prob_background", "prob_method", "prob_result", "context_count", "score", "has_score"
    ]:
        raise ValueError("unsupported edge feature columns")
    papers = data["paper"]
    if (
        papers.x.shape[1] != features.get("embedding_dimension")
        or int(papers.has_embedding.sum()) != features.get("embedding_present")
        or int((~papers.has_embedding).sum()) != features.get("embedding_missing")
    ):
        raise ValueError("paper feature dimension/count differs from manifest")
    if papers.x.shape[1]:
        source = Path(manifest["inputs"]["embedding_run"]) / "embedding_model_manifest.json"
        if (
            str(source) not in manifest["input_checksums"]
            or document(source)["encoder"] != features["encoder"]
            or features["encoder"].get("dimension") != papers.x.shape[1]
        ):
            raise ValueError("embedding encoder differs from Stage 05")
    return features


def _topic_namespace(row, *, evidence=False):
    return (
        row.get("topic_model_version" if evidence else "model_version"),
        row.get("temporal_snapshot_id"),
        row.get("topic_id"),
    )


def load_graph(config):
    """Validate immutable tensor, source, identity, and provenance contracts."""
    import torch

    from ..graph.pyg import load_hetero_graph

    root = Path(config.graph_root).resolve()
    version = config.graph_version or document(root / "latest.json")["graph_version"]
    path = (root / version).resolve()
    if not path.is_relative_to(root) or path.name != version:
        raise ValueError("graph version must be a published directory inside graph_root")
    data = load_hetero_graph(version, config.snapshot_id, root=root)
    manifest = document(path / "manifests/graph_manifest.json")
    if manifest.get("graph_version") != version:
        raise ValueError("graph version differs from its manifest")
    for source, sha in manifest.get("input_checksums", {}).items():
        source_path = Path(source)
        if not source_path.is_file() or file_sha256(source_path) != sha:
            raise ValueError(f"Stage 06 source input checksum mismatch: {source_path.name}")
    if not manifest.get("input_checksums"):
        raise ValueError("Stage 06 source input checksums are unavailable")
    schema = document(path / "reports/graph_schema.json")
    if schema.get("schema_version") != data.schema_version or data.schema_version != "stage06-v1":
        raise ValueError("incompatible graph schema version")
    if schema.get("citation_direction") != "citing_paper_to_cited_paper_verified_source_direction":
        raise ValueError("unverified citation direction")
    if schema.get("intent_probability_order") != ["background", "method", "result"]:
        raise ValueError("unsupported citation-intent label order")
    if set(schema.get("node_types", [])) != set(data.node_types):
        raise ValueError("graph schema node types differ from tensors")
    if {tuple(k) for k in schema.get("relations", [])} != set(data.edge_types):
        raise ValueError("graph schema relations differ from tensors")
    features = _verify_manifests(path, manifest, data)
    if "topic" in data.node_types:
        run = Path(manifest["inputs"]["topic_run"])
        snapshot_path = run / "temporal_snapshot.json"
        if str(snapshot_path) not in manifest["input_checksums"]:
            raise ValueError("topic snapshot checksum missing")
        topic_snapshot = document(snapshot_path)["snapshot_id"]
    node_records, edge_records = {}, {}
    for kind in data.node_types:
        records = list(rows(path / "nodes" / (kind + ".parquet")))
        mapping = list(rows(path / "mappings" / (kind + "_index.parquet")))
        records.sort(key=lambda r: r["graph_index"])
        mapping.sort(key=lambda r: r["graph_index"])
        count = int(data[kind].num_nodes)
        if len(records) != count or len(mapping) != count:
            raise ValueError("node count/index mapping mismatch")
        if manifest.get("statistics", {}).get("node_counts", {}).get(kind, 0) != count:
            raise ValueError("manifest node count mismatch")
        seen = set()
        for i, (record, entry) in enumerate(zip(records, mapping, strict=True)):
            if (
                record["graph_index"] != i
                or entry["graph_index"] != i
                or record.get("node_type") != kind
                or not record.get("identifier_namespace")
                or record["identifier_namespace"] != entry.get("identifier_namespace")
                or record["stable_id"] != entry["stable_id"]
                or record["stable_id"] in seen
                or not record.get("provenance")
            ):
                raise ValueError("unstable node identity/provenance/index alignment")
            seen.add(record["stable_id"])
            if kind == "topic":
                namespace = _topic_namespace(record)
                if (
                    not all(namespace)
                    or not namespace[0].startswith(run.name + ":")
                    or namespace[1] != topic_snapshot
                    or record["stable_id"] != "topic:" + fingerprint(list(namespace))
                ):
                    raise ValueError("topic namespace/model version mismatch")
        if not torch.equal(data[kind].original_index, torch.arange(count)):
            raise ValueError("unexpected Stage 06 graph-local node indices")
        node_records[kind] = records
    for key in data.edge_types:
        records = list(rows(path / "edges" / (key[1] + ".parquet")))
        count = data[key].edge_index.shape[1]
        if len(records) != count:
            raise ValueError("edge sidecar count mismatch")
        derived = key[1] in manifest.get("reverse_relations", {})
        if bool((data[key].derived != derived).any()):
            raise ValueError("derived edge mask differs from relation schema")
        expected = []
        for i, record in enumerate(records):
            source, target = data[key].edge_index[:, i].tolist()
            if (
                (record["source_type"], record["relation"], record["target_type"]) != key
                or (record["source_index"], record["target_index"]) != (source, target)
                or record["source_id"] != node_records[key[0]][source]["stable_id"]
                or record["target_id"] != node_records[key[2]][target]["stable_id"]
                or not record.get("provenance")
            ):
                raise ValueError("edge endpoint mapping/provenance mismatch")
            if record.get("derived") != derived:
                raise ValueError("derived edge mask mismatch")
            score = record.get("assignment_score")
            expected.append([
                *record.get("intent_probabilities", [0.0, 0.0, 0.0]),
                record.get("context_count", 0), score or 0.0, float(score is not None)
            ])
            if key[2] == "topic" and not derived:
                original = record.get("original", {})
                if (
                    _topic_namespace(original, evidence=True)
                    != _topic_namespace(node_records["topic"][target])
                    or original.get("paper_key") != record["source_id"]
                ):
                    raise ValueError("paper/topic evidence namespace mismatch")
        missing = torch.tensor([r.get("missing_intent", True) for r in records])
        if not torch.equal(missing, data[key].missing_intent) or not torch.allclose(
            torch.tensor(expected, dtype=torch.float32), data[key].edge_attr, atol=1e-6,
        ):
            raise ValueError("edge features differ from evidence sidecars")
        edge_records[key] = records
    for key, records in edge_records.items():
        forward = manifest.get("reverse_relations", {}).get(key[1])
        if not forward:
            continue
        originals = edge_records.get((key[2], forward, key[0]), [])
        expected = {
            (r["edge_id"], r["target_id"], r["source_id"]) for r in originals
        }
        actual = {
            (r["derived_from_edge_id"], r["source_id"], r["target_id"]) for r in records
        }
        if expected != actual or len(actual) != len(records):
            raise ValueError("reverse edge provenance/endpoints mismatch")
    return GraphBundle(data, path, manifest, features, node_records, edge_records)


def _pairs(index):
    return {tuple(p) for p in index.t().tolist()}


def sample_negatives(
    sources,
    targets,
    count,
    known_positives,
    *,
    seed=42,
    strategy="uniform",
    target_degrees=None,
    allow_self_loops=False,
    same_type=True,
    excluded=(),
):
    """Sample unique typed candidate non-edges with bounded memory and attempts.

    source/target pools already encode temporal eligibility. Degree weights must
    be computed from the training message graph, not the full positive universe.
    """
    import numpy as np
    import torch

    sources = sorted(set(int(x) for x in sources))
    targets = sorted(set(int(x) for x in targets))
    if count < 0 or strategy not in {"uniform", "degree"}:
        raise ValueError("invalid negative count/strategy")
    if count == 0:
        return torch.empty((2, 0), dtype=torch.long)
    if not sources or not targets:
        raise ValueError("negative candidate pool is empty")
    blocked = set(known_positives) | set(excluded)
    source_set, target_set = set(sources), set(targets)
    blocked_in_pool = {(s, t) for s, t in blocked if s in source_set and t in target_set}
    loops = source_set & target_set if same_type and not allow_self_loops else set()
    available = len(sources) * len(targets) - len(blocked_in_pool)
    available -= sum((i, i) not in blocked_in_pool for i in loops)
    if count > available:
        raise ValueError("insufficient unique eligible non-edges for negative sampling")
    rng = np.random.default_rng(seed)
    probabilities = None
    if strategy == "degree":
        target_degrees = target_degrees or {}
        weights = np.array([float(target_degrees.get(t, 0)) + 1.0 for t in targets])
        if not np.isfinite(weights).all() or (weights <= 0).any():
            raise ValueError("degree weights must be finite training-only counts")
        probabilities = weights / weights.sum()
    sampled = set()
    for _ in range(max(1000, count * 100)):
        source = int(rng.choice(sources))
        target = int(rng.choice(targets, p=probabilities))
        pair = source, target
        if pair in blocked or pair in sampled or (source == target and source in loops):
            continue
        sampled.add(pair)
        if len(sampled) == count:
            return torch.tensor(sorted(sampled), dtype=torch.long).t().contiguous()
    # Dense candidate pools are enumerated only under a strict small-pool budget.
    if len(sources) * len(targets) <= 1_000_000:
        candidates = [
            (s, t)
            for s in sources
            for t in targets
            if (s, t) not in blocked and (s, t) not in sampled and not (s == t and s in loops)
        ]
        weights = None
        if strategy == "degree":
            weights = np.array([float((target_degrees or {}).get(t, 0)) + 1 for _, t in candidates])
            weights /= weights.sum()
        chosen = rng.choice(len(candidates), count - len(sampled), replace=False, p=weights)
        sampled.update(candidates[i] for i in chosen)
        return torch.tensor(sorted(sampled), dtype=torch.long).t().contiguous()
    raise ValueError("negative sampling attempt budget exhausted; reduce ratio or candidate pool")


def _evidence(record):
    temporal = record.get("temporal_eligibility", {})
    values = [a.get("evidence", {}) for a in temporal.get("assessments", [])]
    if temporal.get("evidence"):
        values.append(temporal["evidence"])
    return values or [{}]


def _timestamp(record, policy, source_node):
    evidence = _evidence(record)
    if policy == STRICT:
        values = [e.get("citation_observed_at") for e in evidence if e.get("citation_observed_at")]
    else:
        values = [e.get("citation_observed_at") or e.get("available_at") for e in evidence]
        values = [v for v in values if v]
        if not values:
            values = [source_node.get("publication_date") or source_node.get("publication_year")]
    if not values or any(v is None for v in values):
        raise ValueError(
            "target relation has no supported observation time for chronological split"
        )
    return max(parse_cutoff(value) for value in values)


def _filter_edges(storage, mask):
    import torch

    count = storage.edge_index.shape[1]
    for name, value in list(storage.items()):
        if isinstance(value, torch.Tensor):
            if name == "edge_index":
                storage[name] = value[:, mask]
            elif value.ndim and value.shape[0] == count:
                storage[name] = value[mask]


def _training_view(bundle, config):
    """Keep original indices; historical experiments concern cutoff-resident nodes."""
    import torch

    data = bundle.data.clone()
    policy = str(config.temporal_policy)
    if policy == EXPLORATORY:
        for kind in data.node_types:
            data[kind].temporal_eligible = torch.ones(data[kind].num_nodes, dtype=torch.bool)
        return data
    if bundle.manifest.get("policy") != policy:
        raise ValueError("historical policy differs from Stage 06; rebuild a compatible snapshot")
    temporal = document(bundle.path / "manifests/temporal_manifest.json")
    expected = {k: getattr(config, k + "_cutoff") for k in ("train", "dev", "test")}
    observed = temporal.get("split_cutoffs", {})
    if any(
        not expected[k]
        or k not in observed
        or parse_cutoff(expected[k]) != parse_cutoff(observed[k])
        for k in expected
    ):
        raise ValueError("historical Stage 06 train/dev/test cutoff masks must match configuration")
    if (
        not parse_cutoff(expected["train"])
        < parse_cutoff(expected["dev"])
        < parse_cutoff(expected["test"])
    ):
        raise ValueError("temporal cutoffs must be strictly chronological")
    for kind in data.node_types:
        storage = data[kind]
        if "train_mask" not in storage:
            raise ValueError("historical node visibility masks unavailable")
        visible = storage.train_mask.clone()
        for i, record in enumerate(bundle.node_records[kind]):
            if visible[i] and not all(
                assess_temporal(
                    e,
                    expected["train"],
                    policy,
                    kind="paper" if kind == "paper" else "feature" if kind == "topic" else "edge",
                )["eligible"]
                for e in _evidence(record)
            ):
                raise ValueError("Stage 06 node mask contradicts historical availability")
        storage.temporal_eligible = visible
        storage.x[~visible] = 0
        if kind == "paper":
            if "train_embedding_mask" not in storage:
                raise ValueError("historical embedding visibility mask unavailable")
            present = visible & storage.train_embedding_mask
            storage.x[~present] = 0
            storage.has_embedding &= present
            storage.publication_year[~visible] = 0
            storage.has_publication_year &= visible
    for key in data.edge_types:
        storage = data[key]
        if "train_mask" not in storage:
            raise ValueError("historical edge visibility mask unavailable")
        keep = storage.train_mask.clone()
        keep &= data[key[0]].temporal_eligible[storage.edge_index[0]]
        keep &= data[key[2]].temporal_eligible[storage.edge_index[1]]
        for i, record in enumerate(bundle.edge_records[key]):
            if keep[i] and not all(
                assess_temporal(e, expected["train"], policy, kind="edge")["eligible"]
                for e in _evidence(record)
            ):
                raise ValueError("Stage 06 edge mask contradicts historical availability")
        if "train_intent" not in storage or "train_missing_intent" not in storage:
            raise ValueError("historical citation-intent visibility masks unavailable")
        storage.edge_attr[:, :3] = storage.train_intent
        storage.edge_attr[:, 3] = storage.train_context_count
        storage.missing_intent = storage.train_missing_intent.clone()
        _filter_edges(storage, keep)
    # Future visibility tensors are never supplied to a model or sampler.
    for storage in data.stores:
        for name in list(storage):
            if name.startswith(("train_", "dev_", "test_")):
                del storage[name]
    return data


def _family(key, relation):
    """Conservative same-endpoint semantic family incl derived/relabelled facts."""
    source, _, target = relation
    if key[0] == source and key[2] == target:
        return "forward"
    if key[0] == target and key[2] == source:
        return "reverse"
    return None


def _mask_targets(data, bundle, relation, message_pairs):
    import torch

    reverse_names = bundle.manifest.get("reverse_relations", {})
    for key in list(data.edge_types):
        storage = data[key]
        if relation[1] == "cites" and "citation_context" in (key[0], key[2]):
            _filter_edges(storage, torch.zeros(storage.edge_index.shape[1], dtype=torch.bool))
            continue
        family = _family(key, relation)
        if not family:
            continue
        reverse = family == "reverse" or reverse_names.get(key[1]) == relation[1]
        selected = []
        for source, target in storage.edge_index.t().tolist():
            selected.append(
                (target, source) in message_pairs if reverse else (source, target) in message_pairs
            )
        _filter_edges(storage, torch.tensor(selected, dtype=torch.bool))
    # Counts must describe the safe message graph rather than withheld targets.
    for kind, rel in (("author", "authored_by"), ("topic", "associated_with_topic")):
        if kind in data.node_types:
            data[kind].x.zero_()
            key = ("paper", rel, kind)
            if key in data.edge_types and data[kind].x.shape[1]:
                idx = data[key].edge_index[1]
                data[kind].x[:, 0].scatter_add_(0, idx, torch.ones(len(idx)))


def assert_no_target_leakage(data, relation, supervision_pairs, reverse_relations=None):
    """Reject held-out facts through any matching endpoint type or reverse alias."""
    targets = set(supervision_pairs)
    reverse_relations = reverse_relations or {}
    for key in data.edge_types:
        family = _family(key, relation)
        if not family:
            if relation[1] == "cites" and "citation_context" in (key[0], key[2]):
                if data[key].edge_index.shape[1]:
                    raise ValueError("citation context paths expose target relations")
            continue
        pairs = _pairs(data[key].edge_index)
        if family == "reverse" or reverse_relations.get(key[1]) == relation[1]:
            pairs = {(t, s) for s, t in pairs}
        if pairs & targets:
            raise ValueError(
                "supervision edge remains in message passing through a duplicate/alias"
            )


def prepare_experiment(bundle, config):
    """Create fixed candidate sets and a disjoint graph without source mutation."""
    import random
    from collections import Counter

    import torch

    try:
        relation = TASKS[config.task]
    except KeyError as error:
        raise ValueError("unsupported Stage 07 task") from error
    if relation not in bundle.data.edge_types or not bundle.data[relation].edge_index.numel():
        raise ValueError(
            f"no eligible observed {relation[1]} labels; do not invent training targets"
        )
    records = bundle.edge_records.get(relation, [])
    if len(records) != bundle.data[relation].edge_index.shape[1]:
        raise ValueError("target relation evidence sidecar is required")
    if config.task == "verified_topic_prediction":
        for record in records:
            original = record.get("original", {})
            if (
                record.get("evidence_tier") != "HUMAN_VERIFIED"
                or original.get("review_status") != "human_verified"
                or not original.get("evidence_text_span")
            ):
                raise ValueError("verified topic targets require grounded human-reviewed evidence")
    if not 0 < config.message_fraction < 1 or not 0 < config.train_fraction < 1:
        raise ValueError("training/message fractions must be strictly between zero and one")
    if not 0 < config.dev_fraction < 1 - config.train_fraction:
        raise ValueError("train/dev/test proportions must leave each split nonempty")
    if config.negative_ratio < 1:
        raise ValueError("negative_ratio must be positive")
    data = _training_view(bundle, config)
    policy = str(config.temporal_policy)
    known = _pairs(bundle.data[relation].edge_index)
    if relation[0] == relation[2] and not config.allow_self_loops:
        eligible = {(s, t) for s, t in known if s != t}
    else:
        eligible = set(known)
    eligible = {
        (s, t)
        for s, t in eligible
        if data[relation[0]].temporal_eligible[s] and data[relation[2]].temporal_eligible[t]
    }
    rng = random.Random(config.split_seed)
    selected = sorted(eligible)
    rng.shuffle(selected)
    selected = selected[: config.max_edges]
    positives = {}
    if policy == EXPLORATORY:
        n_train = int(len(selected) * config.train_fraction)
        n_dev = int(len(selected) * config.dev_fraction)
        positives = {
            "train": selected[:n_train],
            "dev": selected[n_train : n_train + n_dev],
            "test": selected[n_train + n_dev :],
        }
    else:
        cutoffs = {
            k: parse_cutoff(getattr(config, k + "_cutoff")) for k in ("train", "dev", "test")
        }
        timestamps = {}
        for pair, record in zip(
            bundle.data[relation].edge_index.t().tolist(), records, strict=True
        ):
            pair = tuple(pair)
            if pair not in eligible:
                continue
            if policy == STRICT and config.task != "citation_link_prediction":
                dates = [
                    e.get("available_at") or e.get("feature_available_at")
                    for e in _evidence(record)
                ]
                if not dates or not all(dates):
                    raise ValueError("verified relation label availability is unknown")
                date = max(parse_cutoff(v) for v in dates)
            else:
                date = _timestamp(record, policy, bundle.node_records[relation[0]][pair[0]])
            # First observed instance defines a relationship; later duplicates are not new targets.
            timestamps[pair] = min(date, timestamps.get(pair, date))
        positives = {name: [] for name in cutoffs}
        for pair in selected:
            for name, cutoff in cutoffs.items():
                if timestamps[pair] <= cutoff:
                    positives[name].append(pair)
                    break
    for name, pairs in positives.items():
        if not pairs:
            raise ValueError(
                f"{name} has no eligible positive labels; more verified data is required"
            )
    n_message = max(1, int(len(positives["train"]) * config.message_fraction))
    if n_message >= len(positives["train"]):
        raise ValueError("not enough training positives for disjoint supervision and message edges")
    message_pairs = set(positives["train"][:n_message])
    positives["train"] = positives["train"][n_message:]
    _mask_targets(data, bundle, relation, message_pairs)
    held_out = set().union(*(set(v) for v in positives.values()))
    assert_no_target_leakage(data, relation, held_out, bundle.manifest.get("reverse_relations"))
    # Explicit topic UNKNOWN records are not reinterpreted as negative supervision.
    excluded_unknown = set()
    if config.task == "verified_topic_prediction":
        paper_ids = {r["stable_id"]: i for i, r in enumerate(bundle.node_records["paper"])}
        topic_ids = {r["topic_id"]: i for i, r in enumerate(bundle.node_records["topic"])}
        for record in rows(bundle.path / "evidence/paper_topic_evidence.parquet"):
            if record.get("evidence_label") == "UNKNOWN":
                p, t = paper_ids.get(record.get("paper_key")), topic_ids.get(record.get("topic_id"))
                if p is not None and t is not None:
                    excluded_unknown.add((p, t))
    targets = data[relation[2]].temporal_eligible.nonzero().flatten().tolist()
    degrees = Counter(data[relation].edge_index[1].tolist())
    negatives_seen, splits, counts = set(), {}, {}
    for split_index, (name, positive) in enumerate(positives.items()):
        negative = []
        for query_index, (source, count) in enumerate(
            sorted(Counter(s for s, _ in positive).items())
        ):
            sampled = sample_negatives(
                [source],
                targets,
                count * config.negative_ratio,
                known,
                seed=config.split_seed + 100_003 * (split_index + 1) + query_index,
                strategy=config.negative_strategy,
                target_degrees=degrees,
                allow_self_loops=config.allow_self_loops,
                same_type=relation[0] == relation[2],
                excluded=negatives_seen | excluded_unknown,
            )
            pairs = sampled.t().tolist()
            negative.extend(tuple(p) for p in pairs)
            negatives_seen.update(tuple(p) for p in pairs)
        pairs = torch.tensor(positive + negative, dtype=torch.long).t().contiguous()
        labels = torch.cat((torch.ones(len(positive)), torch.zeros(len(negative))))
        splits[name] = {"pairs": pairs, "labels": labels}
        counts[name] = {
            "positives": len(positive),
            "sampled_non_edges": len(negative),
            "candidate_sha256": fingerprint([pairs.tolist(), labels.tolist()]),
        }
    candidate_sets = [_pairs(value["pairs"]) for value in splits.values()]
    if any(a & b for i, a in enumerate(candidate_sets) for b in candidate_sets[i + 1 :]):
        raise ValueError("candidate pairs overlap between splits")
    manifest = {
        "schema_version": "stage07-splits-v1",
        "graph_version": bundle.manifest["graph_version"],
        "snapshot_id": bundle.manifest["snapshot_id"],
        "task": config.task,
        "target_relation": list(relation),
        "policy": policy,
        "split_seed": config.split_seed,
        "split_method": "grouped_pair_transductive"
        if policy == EXPLORATORY
        else "chronological_cutoff_resident_nodes_fixed_training_graph",
        "cutoffs": {k: getattr(config, k + "_cutoff", None) for k in ("train", "dev", "test")},
        "known_positive_pairs": len(known),
        "selected_positive_pairs": len(selected),
        "message_positive_pairs": len(message_pairs),
        "splits": counts,
        "selection_cap": config.max_edges,
        "official_ogb_splits_modified": False,
        "official_splits_reused_as_link_labels": False,
        "strict_temporal_forecasting": policy == STRICT,
        "publication_date_proxy": policy == "PUBLICATION_DATE_PROXY",
        "future_node_inductive_evaluation": False,
        "score_semantics": "relative_link_scores_not_research_gap_probabilities",
    }
    negative_manifest = {
        "strategy": config.negative_strategy,
        "negative_ratio": config.negative_ratio,
        "seed": config.split_seed,
        "fixed_across_models": True,
        "exclusion_universe": "all_observed_target_positives_in_loaded_graph_horizon",
        "future_positive_identities_used_only_for_candidate_label_exclusion": True,
        "future_positive_features_used": False,
        "duplicate_negatives": 0,
        "degree_statistics_source": "training_message_graph_only",
        "candidate_pool": "eligible_target_nodes_conditioned_on_each_positive_source",
        "negative_label_semantics": "sampled_unobserved_pairs_not_verified_negative_ground_truth",
        "unknown_topic_evidence_excluded": len(excluded_unknown),
        "prospective_future_positive_universe_available": False,
    }
    audit = {
        "status": "PASSED",
        "target_overlap": 0,
        "split_pair_overlap": 0,
        "duplicate_observations_grouped": len(records) - len(known),
        "reverse_and_same_endpoint_aliases_masked": True,
        "citation_context_paths_removed": config.task == "citation_link_prediction",
        "aggregate_features_recomputed_from_message_graph": True,
        "all_evaluation_uses_fixed_training_graph": True,
        "future_edges_features_excluded": policy != EXPLORATORY,
        "historical_claim": policy == STRICT,
        "temporal_policy": policy,
        "limitations": [
            "Unobserved pairs are not confirmed negatives.",
            "Citation prediction does not establish research-gap validity.",
        ]
        + (
            ["Exploratory transductive benchmark; no forecasting claim."]
            if policy == EXPLORATORY
            else []
        ),
    }
    return PreparedExperiment(data, relation, splits, manifest, negative_manifest, audit)
