"""Synthetic learning-contract tests; no scholarly prediction metrics are claimed."""

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
HeteroData = pytest.importorskip("torch_geometric.data").HeteroData

from ci_hgnn_rgd.learning.config import Stage07Config, change_config  # noqa: E402
from ci_hgnn_rgd.learning.data import (  # noqa: E402
    EXPLORATORY,
    STRICT,
    GraphBundle,
    assert_no_target_leakage,
    load_graph,
    prepare_experiment,
    sample_negatives,
)


def miniature_bundle(tmp_path, *, policy=EXPLORATORY):
    """All fixture values and identities below are deliberately synthetic."""
    data = HeteroData()
    provenance = [{"source_dataset": "synthetic", "synthetic": True}]
    nodes = {}
    for kind, count, width in (("paper", 12, 4), ("author", 12, 1), ("topic", 3, 1)):
        data[kind].num_nodes = count
        data[kind].x = torch.arange(count * width, dtype=torch.float32).reshape(count, width)
        data[kind].original_index = torch.arange(count)
        data[kind].temporal_eligible = torch.ones(count, dtype=torch.bool)
        nodes[kind] = [
            {
                "stable_id": f"synthetic:{kind}:{i}",
                "graph_index": i,
                "provenance": provenance,
                "publication_date": "2019-01-01",
                "publication_year": 2019,
                "topic_id": f"synthetic-topic:{i}",
                "model_version": "synthetic-model-v1",
                "temporal_snapshot_id": "synthetic-snapshot",
                "source_split": "official-train",
                "temporal_eligibility": {
                    "assessments": [
                        {
                            "evidence": {
                                "available_at": "2019-01-01",
                                "publication_date": "2019-01-01",
                                "feature_available_at": "2019-01-01",
                            }
                        }
                    ]
                },
            }
            for i in range(count)
        ]
        for split in ("train", "dev", "test"):
            data[kind][split + "_mask"] = torch.ones(count, dtype=torch.bool)
    data["paper"].has_embedding = torch.ones(12, dtype=torch.bool)
    data["paper"].publication_year = torch.full((12,), 2019.0)
    data["paper"].has_publication_year = torch.ones(12, dtype=torch.bool)
    data["paper"].text_available = torch.ones(12, dtype=torch.bool)
    for split in ("train", "dev", "test"):
        data["paper"][split + "_embedding_mask"] = torch.ones(12, dtype=torch.bool)
    edge_records = {}

    def edges(key, pairs, *, reverse=False):
        index = torch.tensor(pairs, dtype=torch.long).t().contiguous()
        n = len(pairs)
        data[key].edge_index = index
        data[key].edge_attr = torch.zeros((n, 6))
        data[key].missing_intent = torch.ones(n, dtype=torch.bool)
        data[key].derived = torch.full((n,), reverse, dtype=torch.bool)
        edge_records[key] = []
        for i, (source, target) in enumerate(pairs):
            date = "2020-01-01" if i < n // 2 else "2022-01-01" if i < n * 3 // 4 else "2023-01-01"
            edge_records[key].append(
                {
                    "edge_id": f"synthetic:{key[1]}:{i}",
                    "source_index": source,
                    "target_index": target,
                    "provenance": provenance,
                    "derived": reverse,
                    "temporal_eligibility": {
                        "assessments": [
                            {
                                "evidence": {
                                    "available_at": date,
                                    "citation_observed_at": date,
                                    "publication_date": "2019-01-01",
                                }
                            }
                        ]
                    },
                }
            )
        for split, end in (("train", n // 2), ("dev", n * 3 // 4), ("test", n)):
            data[key][split + "_mask"] = torch.arange(n) < end
            data[key][split + "_intent"] = torch.zeros((n, 3))
            data[key][split + "_context_count"] = torch.zeros(n)
            data[key][split + "_missing_intent"] = torch.ones(n, dtype=torch.bool)

    cites = [(i, (i + shift) % 12) for shift in (1, 3) for i in range(12)]
    edges(("paper", "cites", "paper"), cites)
    edges(("paper", "rev_cites", "paper"), [(t, s) for s, t in cites], reverse=True)
    authors = [(i, i) for i in range(12)] + [(i, (i + 2) % 12) for i in range(12)]
    edges(("paper", "authored_by", "author"), authors)
    edges(("author", "author_of", "paper"), [(t, s) for s, t in authors], reverse=True)
    edges(("paper", "associated_with_topic", "topic"), [(i, i % 3) for i in range(12)])
    (tmp_path / "manifests").mkdir(parents=True, exist_ok=True)
    cutoffs = {"train": "2021-12-31", "dev": "2022-12-31", "test": "2023-12-31"}
    (tmp_path / "manifests/temporal_manifest.json").write_text(
        json.dumps({"split_cutoffs": cutoffs})
    )
    return GraphBundle(
        data,
        tmp_path,
        {
            "graph_version": "synthetic-graph",
            "snapshot_id": "synthetic-snapshot",
            "policy": policy,
            "reverse_relations": {"rev_cites": "cites", "author_of": "authored_by"},
        },
        {"encoder": {"backend": "synthetic"}},
        nodes,
        edge_records,
    )


def chronological_config(policy=STRICT):
    return Stage07Config(
        temporal_policy=policy,
        train_cutoff="2021-12-31",
        dev_cutoff="2022-12-31",
        test_cutoff="2023-12-31",
    )


@pytest.mark.parametrize("strategy", ["uniform", "degree"])
def test_negative_sampler_is_deterministic_unique_typed_and_excludes_horizon_positives(strategy):
    positives = {(0, 1), (1, 2), (2, 3)}
    kwargs = {"seed": 57, "strategy": strategy, "target_degrees": {2: 9}, "same_type": True}
    first = sample_negatives([0, 1, 2], [0, 1, 2, 3], 5, positives, **kwargs)
    second = sample_negatives([0, 1, 2], [0, 1, 2, 3], 5, positives, **kwargs)
    assert torch.equal(first, second)
    pairs = set(map(tuple, first.t().tolist()))
    assert len(pairs) == 5 and not pairs & positives
    assert all(s in {0, 1, 2} and t in {0, 1, 2, 3} and s != t for s, t in pairs)


def test_bipartite_negative_indices_do_not_equate_namespaces():
    values = sample_negatives([0], [0], 1, set(), same_type=False)
    assert values.tolist() == [[0], [0]]


def test_negative_sampling_temporal_pool_and_infeasible_budget():
    pairs = sample_negatives([1], [2, 4], 2, set())
    assert set(pairs[1].tolist()) == {2, 4}
    with pytest.raises(ValueError, match="insufficient"):
        sample_negatives([0], [0, 1], 1, {(0, 1)})
    with pytest.raises(ValueError, match="candidate pool"):
        sample_negatives([], [1], 1, set())


def test_pair_split_reproducibility_and_no_leakage_through_reverse_or_duplicates(tmp_path):
    bundle = miniature_bundle(tmp_path)
    key = ("paper", "cites", "paper")
    for name, value in list(bundle.data[key].items()):
        if isinstance(value, torch.Tensor):
            bundle.data[key][name] = (
                torch.cat([value, value[:, :1]], 1)
                if name == "edge_index"
                else torch.cat([value, value[:1]])
            )
    bundle.edge_records[key].append(bundle.edge_records[key][0])
    first = prepare_experiment(bundle, Stage07Config())
    second = prepare_experiment(bundle, Stage07Config(seed=99))
    assert first.manifest == second.manifest
    assert first.audit["duplicate_observations_grouped"] == 1
    candidate_sets = []
    for name in first.splits:
        assert torch.equal(first.splits[name]["pairs"], second.splits[name]["pairs"])
        pairs = first.splits[name]["pairs"]
        labels = first.splits[name]["labels"]
        positives = set(map(tuple, pairs[:, labels.bool()].t().tolist()))
        assert_no_target_leakage(first.data, key, positives, bundle.manifest["reverse_relations"])
        candidate_sets.append(set(map(tuple, pairs.t().tolist())))
    assert not candidate_sets[0] & candidate_sets[1] and not candidate_sets[1] & candidate_sets[2]
    assert bundle.data[key].edge_index.shape[1] == 25


def test_same_endpoint_alias_cannot_reveal_targets(tmp_path):
    bundle = miniature_bundle(tmp_path)
    alias = ("paper", "alternate_label", "paper")
    for name, value in bundle.data["paper", "cites", "paper"].items():
        bundle.data[alias][name] = value.clone()
    bundle.edge_records[alias] = bundle.edge_records["paper", "cites", "paper"]
    prepared = prepare_experiment(bundle, Stage07Config())
    positives = set(
        map(
            tuple,
            prepared.splits["test"]["pairs"][:, prepared.splits["test"]["labels"].bool()]
            .t()
            .tolist(),
        )
    )
    assert_no_target_leakage(
        prepared.data, prepared.relation, positives, bundle.manifest["reverse_relations"]
    )
    prepared.data[alias].edge_index = torch.tensor([next(iter(positives))]).t()
    with pytest.raises(ValueError, match="supervision edge"):
        assert_no_target_leakage(prepared.data, prepared.relation, positives)


def test_auxiliary_authorship_recomputes_counts_and_preserves_official_source_splits(tmp_path):
    bundle = miniature_bundle(tmp_path)
    config = Stage07Config(task="authorship_reconstruction")
    prepared = prepare_experiment(bundle, config)
    degree = torch.bincount(prepared.data[prepared.relation].edge_index[1], minlength=12).float()
    assert torch.equal(prepared.data["author"].x[:, 0], degree)
    assert all(row["source_split"] == "official-train" for row in bundle.node_records["paper"])
    assert not prepared.manifest["official_ogb_splits_modified"]


def test_missing_citation_and_unverified_topic_targets_fail_honestly(tmp_path):
    bundle = miniature_bundle(tmp_path)
    del bundle.data["paper", "cites", "paper"]
    with pytest.raises(ValueError, match="do not invent"):
        prepare_experiment(bundle, Stage07Config())
    with pytest.raises(ValueError, match="no eligible observed investigates_topic"):
        prepare_experiment(bundle, Stage07Config(task="verified_topic_prediction"))
    key = ("paper", "investigates_topic", "topic")
    for name, value in bundle.data["paper", "associated_with_topic", "topic"].items():
        bundle.data[key][name] = value.clone()
    bundle.edge_records[key] = bundle.edge_records["paper", "associated_with_topic", "topic"]
    with pytest.raises(ValueError, match="human-reviewed"):
        prepare_experiment(bundle, Stage07Config(task="verified_topic_prediction"))


def test_max_edges_retains_full_positive_exclusion_universe(tmp_path):
    bundle = miniature_bundle(tmp_path)
    prepared = prepare_experiment(bundle, Stage07Config(max_edges=16))
    known = set(map(tuple, bundle.data[prepared.relation].edge_index.t().tolist()))
    assert prepared.manifest["known_positive_pairs"] == 24
    assert prepared.manifest["selected_positive_pairs"] == 16
    for split in prepared.splits.values():
        negatives = set(map(tuple, split["pairs"][:, ~split["labels"].bool()].t().tolist()))
        assert not negatives & known


def test_strict_chronology_excludes_future_edges_features_and_rejects_unknown_masks(tmp_path):
    bundle = miniature_bundle(tmp_path, policy=STRICT)
    bundle.data["paper"].train_embedding_mask[0] = False
    prepared = prepare_experiment(bundle, chronological_config())
    assert prepared.manifest["strict_temporal_forecasting"]
    assert not prepared.data["paper"].has_embedding[0]
    assert torch.count_nonzero(prepared.data["paper"].x[0]) == 0
    train_pairs = set(map(tuple, prepared.data[prepared.relation].edge_index.t().tolist()))
    original_train = set(map(tuple, bundle.data[prepared.relation].edge_index[:, :12].t().tolist()))
    assert train_pairs <= original_train
    assert "test_mask" not in prepared.data["paper"]
    bundle.node_records["paper"][0]["temporal_eligibility"] = {"assessments": [{"evidence": {}}]}
    with pytest.raises(ValueError, match="historical availability"):
        prepare_experiment(bundle, chronological_config())


def test_strict_observation_time_required_and_exploratory_cannot_be_upgraded(tmp_path):
    bundle = miniature_bundle(tmp_path)
    with pytest.raises(ValueError, match="rebuild a compatible"):
        prepare_experiment(bundle, chronological_config())
    bundle.manifest["policy"] = STRICT
    for row in bundle.edge_records["paper", "cites", "paper"]:
        row["temporal_eligibility"]["assessments"][0]["evidence"].pop("citation_observed_at")
    with pytest.raises(ValueError, match="observation time"):
        prepare_experiment(bundle, chronological_config())


def test_proxy_experiment_is_labelled_and_requires_matching_masks(tmp_path):
    policy = "PUBLICATION_DATE_PROXY"
    bundle = miniature_bundle(tmp_path, policy=policy)
    prepared = prepare_experiment(bundle, chronological_config(policy))
    assert prepared.manifest["publication_date_proxy"]
    assert not prepared.manifest["strict_temporal_forecasting"]
    with pytest.raises(ValueError, match="cutoff masks"):
        prepare_experiment(
            bundle, change_config(chronological_config(policy), train_cutoff="2020-12-31")
        )


def test_loader_round_trip_and_detects_changed_source_input(tmp_path):
    from stage06_helpers import fixture_config

    from ci_hgnn_rgd.graph.workflow import build_graph

    config = fixture_config(tmp_path)
    built = build_graph(config)
    learning = Stage07Config(graph_root=config.output_dir, graph_version=built["graph_version"])
    bundle = load_graph(learning)
    assert bundle.data["paper"].num_nodes == 3
    assert bundle.node_records["paper"][0]["stable_id"] == "p:1"
    source = config.inputs.stage03_run / "papers.jsonl"
    source.write_text(source.read_text() + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="source input checksum"):
        load_graph(learning)


def test_loader_rejects_graph_traversal_and_snapshot_mismatch(tmp_path):
    with pytest.raises(ValueError, match="published directory"):
        load_graph(Stage07Config(graph_root=tmp_path, graph_version="../outside"))
