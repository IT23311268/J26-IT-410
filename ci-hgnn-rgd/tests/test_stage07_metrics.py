"""Synthetic score/graph fixtures test software, never research performance."""

import json

import numpy as np
import pytest

from ci_hgnn_rgd.learning.baselines import BaselineModel
from ci_hgnn_rgd.learning.metrics import (
    evaluate_scores,
    grouped_metrics,
    paired_comparison,
    summarize_seeds,
)


@pytest.fixture
def predictions():
    pairs = np.array([[0, 0, 0, 1, 1, 1], [1, 2, 3, 0, 2, 3]])
    labels = np.array([1, 0, 0, 0, 1, 0])
    scores = np.array([0.9, 0.8, 0.1, 0.9, 0.8, 0.1])
    return pairs, labels, scores


def test_ap_auc_and_valid_query_ranking(predictions):
    from sklearn.metrics import average_precision_score, roc_auc_score

    pairs, labels, scores = predictions
    result = evaluate_scores(pairs, labels, scores, ks=(1, 2, 10))
    assert result["average_precision"] == pytest.approx(average_precision_score(labels, scores))
    assert result["roc_auc"] == pytest.approx(roc_auc_score(labels, scores))
    assert result["ranking"]["mean_reciprocal_rank"] == 0.75
    assert result["ranking"]["precision_at_1"] == 0.5
    assert result["ranking"]["recall_at_2"] == 1.0
    assert result["ranking"]["hits_at_2"] == 1.0
    assert result["ranking"]["precision_at_10"] == pytest.approx(1 / 3)
    assert result["negative_to_positive_ratio"] == 2.0
    assert not result["protocol"]["full_node_ranking"]


def test_conservative_ties_and_order_independence():
    pairs = np.array([[0, 0, 0], [1, 2, 3]])
    labels, scores = np.array([1, 0, 0]), np.ones(3)
    result = evaluate_scores(pairs, labels, scores)
    assert result["average_precision"] == pytest.approx(1 / 3)
    assert result["roc_auc"] == 0.5
    assert result["ranking"]["mean_reciprocal_rank"] == pytest.approx(1 / 3)
    assert result["ranking"]["hits_at_1"] == 0
    perm = [2, 0, 1]
    assert evaluate_scores(pairs[:, perm], labels[perm], scores[perm]) == result


@pytest.mark.parametrize("labels", [[1, 1], [0, 0]])
def test_uninformative_queries_have_no_mrr(labels):
    result = evaluate_scores(np.array([[0, 0], [1, 2]]), labels, [0.2, 0.1])
    assert result["ranking"]["mean_reciprocal_rank"] is None
    assert result["ranking"]["query_coverage"] == 0
    assert result["roc_auc"] is None


@pytest.mark.parametrize("fault", ["duplicate", "nan", "labels", "alignment", "float_indices"])
def test_metrics_reject_invalid_candidates(predictions, fault):
    pairs, labels, scores = predictions
    if fault == "duplicate":
        pairs[:, 1] = pairs[:, 0]
    elif fault == "nan":
        scores[0] = np.nan
    elif fault == "labels":
        labels[0] = -1
    elif fault == "alignment":
        labels = labels[:-1]
    else:
        pairs = pairs.astype(float)
    with pytest.raises(ValueError):
        evaluate_scores(pairs, labels, scores)


def test_query_bootstrap_reproducible_and_single_query_unavailable(predictions):
    one = evaluate_scores(*predictions, bootstrap_samples=30, seed=7)
    two = evaluate_scores(*predictions, bootstrap_samples=30, seed=7)
    assert one == two
    assert one["bootstrap"]["unit"] == "source_query"
    assert one["bootstrap"]["intervals"]["average_precision"]["valid_replicates"] == 30
    pairs, labels, scores = predictions
    small = evaluate_scores(pairs[:, :3], labels[:3], scores[:3], bootstrap_samples=10)
    assert small["bootstrap"]["status"] == "INSUFFICIENT_QUERIES"
    assert small["bootstrap"]["intervals"]["average_precision"]["lower"] is None


def test_grouped_field_year_and_cold_start_cohorts(predictions):
    groups = grouped_metrics(*predictions, source_groups={0: ["physics", "optics"], 1: "math"})
    assert groups["physics"]["samples"] == groups["optics"]["samples"] == 3
    assert groups["math"]["ranking"]["mean_reciprocal_rank"] == 0.5
    years = grouped_metrics(*predictions, source_groups={0: 2020})
    assert set(years) == {"2020", "unknown"}
    cold = grouped_metrics(*predictions, source_groups={0: "cold-start", 1: "seen"})
    assert cold["seen"]["samples"] == 3


def test_paired_comparison_requires_same_candidates_and_bootstraps_queries(predictions):
    pairs, labels, scores = predictions
    result = paired_comparison(pairs, labels, scores, scores, bootstrap_samples=20)
    assert result["difference"] == result["lower"] == result["upper"] == 0
    assert not result["significance_claim"]
    with pytest.raises(ValueError):
        paired_comparison(pairs, labels, scores, scores[:-1])


def test_seed_summary_does_not_invent_single_seed_variance():
    one = summarize_seeds([{"seed": 42, "average_precision": 0.6}])
    assert one["sample_standard_deviation"] is None
    measured = summarize_seeds(
        [
            {"seed": 1, "average_precision": 0.4},
            {"seed": 2, "average_precision": 0.6},
        ]
    )
    assert measured["mean"] == 0.5
    assert measured["sample_standard_deviation"] == pytest.approx(np.sqrt(0.02))
    with pytest.raises(ValueError, match="distinct"):
        summarize_seeds([{"seed": 1, "average_precision": 0.4}] * 2)


@pytest.fixture
def graph():
    torch = pytest.importorskip("torch")
    HeteroData = pytest.importorskip("torch_geometric.data").HeteroData
    data = HeteroData()
    data["paper"].x = torch.tensor([[1.0, 0], [1.0, 1], [0, 1.0], [0, 0]])
    data["paper"].num_nodes = 4
    data["paper"].has_embedding = torch.tensor([True, True, True, False])
    data["paper", "cites", "paper"].edge_index = torch.tensor([[0, 0, 1, 2], [1, 2, 2, 3]])
    data["author"].x = torch.tensor([[1.0], [2.0]])
    data["author"].num_nodes = 2
    data["paper", "authored_by", "author"].edge_index = torch.tensor([[0, 1], [0, 1]])
    return data


@pytest.mark.parametrize(
    "name", ["cosine", "common_neighbors", "preferential_attachment", "logistic_regression"]
)
def test_baselines_fit_predict_safe_round_trip(graph, predictions, tmp_path, name):
    pairs, labels, _ = predictions
    model = BaselineModel(name, graph, ("paper", "cites", "paper"), seed=7).fit(pairs, labels)
    actual = model.predict(pairs)
    assert actual.shape == labels.shape and np.isfinite(actual).all()
    path = model.save(tmp_path / name)
    assert path.suffix == ".json"
    loaded = BaselineModel.load(path, graph, ("paper", "cites", "paper"))
    assert np.allclose(loaded.predict(pairs), actual)
    with pytest.raises(FileExistsError):
        model.save(path)


def test_cosine_and_common_neighbor_definitions(graph):
    pairs = np.array([[0, 0], [1, 3]])
    model = BaselineModel("cosine", graph, ("paper", "cites", "paper")).fit(pairs, [1, 0])
    assert model.predict(pairs) == pytest.approx([1 / np.sqrt(2), 0])
    neighbor = BaselineModel("common_neighbors", graph, ("paper", "cites", "paper"))
    neighbor.fit(pairs, [1, 0])
    assert neighbor.predict(pairs).tolist() == [1, 1]


@pytest.mark.parametrize("name", ["cosine", "common_neighbors"])
def test_bipartite_incompatible_features_report_unavailable(graph, name):
    with pytest.raises(ValueError, match="unavailable"):
        BaselineModel(name, graph, ("paper", "authored_by", "author"))


def test_logistic_scaler_uses_training_pairs_only(graph):
    relation = ("paper", "cites", "paper")
    pairs, labels = np.array([[0, 1, 2, 3], [1, 0, 3, 0]]), [1, 0, 1, 0]
    model = BaselineModel("logistic_regression", graph, relation).fit(pairs, labels)
    assert model.state["mean"] == pytest.approx(model._pair_features(pairs)[0].mean(axis=0))
    before = json.dumps(model.state, sort_keys=True)
    model.predict(np.array([[3, 3], [1, 2]]))
    assert json.dumps(model.state, sort_keys=True) == before


def test_baselines_use_message_passing_degrees_not_held_out_labels(graph):
    pairs = np.array([[0, 3], [2, 0]])
    model = BaselineModel("preferential_attachment", graph, ("paper", "cites", "paper"))
    model.fit(pairs, [1, 0])
    assert model.predict(pairs).tolist() == [4, 0]
    flipped = BaselineModel("preferential_attachment", graph, ("paper", "cites", "paper"))
    flipped.fit(pairs, [0, 1])
    assert np.array_equal(flipped.predict(pairs), model.predict(pairs))


def test_baseline_checkpoint_checks_graph_and_dimensions(graph, predictions, tmp_path):
    pairs, labels, _ = predictions
    relation = ("paper", "cites", "paper")
    model = BaselineModel("logistic_regression", graph, relation).fit(pairs, labels)
    path = model.save(tmp_path / "model.json")
    bad_graph = graph.clone()
    bad_graph[relation].edge_index = bad_graph[relation].edge_index[:, :1]
    with pytest.raises(ValueError, match="graph mismatch"):
        BaselineModel.load(path, bad_graph, relation)
    content = json.loads(path.read_text())
    content["state"]["scale"] = [0] * 10
    path.write_text(json.dumps(content))
    with pytest.raises(ValueError, match="scale"):
        BaselineModel.load(path, graph, relation)
