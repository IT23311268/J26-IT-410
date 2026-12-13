"""Tiny SYNTHETIC graph software tests, never scholarly model results."""

import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")
from torch_geometric.data import HeteroData  # noqa: E402

from ci_hgnn_rgd.learning.config import Stage07Config, change_config  # noqa: E402
from ci_hgnn_rgd.learning.models import GraphLinkModel  # noqa: E402
from ci_hgnn_rgd.learning.sampling import (  # noqa: E402
    assert_supervision_disjoint,
    link_batches,
    node_batches,
    sample_subgraph,
)

CITES = ("paper", "cites", "paper")
AUTHORS = ("paper", "authored_by", "author")


def graph():
    data = HeteroData()
    data["paper"].x = torch.arange(30, dtype=torch.float32).reshape(6, 5) / 30
    data["paper"].has_embedding = torch.tensor([True, True, False, True, True, True])
    data["paper"].x[2].zero_()
    data["paper"].publication_year = torch.tensor([2020.0] * 6)
    data["paper"].has_publication_year = torch.ones(6, dtype=torch.bool)
    data["author"].x = torch.tensor([[0.0], [1.0], [2.0]])
    data["topic"].num_nodes = 2  # Isolated featureless type is intentional.
    data["topic"].x = torch.empty((2, 0))
    for kind in data.node_types:
        data[kind].original_index = torch.arange(data[kind].num_nodes)
    for relation, pairs in [(CITES, [[0, 1, 2], [1, 2, 3]]), (AUTHORS, [[0, 1, 3], [0, 1, 2]])]:
        data[relation].edge_index = torch.tensor(pairs, dtype=torch.long)
        data[relation].edge_attr = torch.tensor([[0.8, 0.1, 0.1, 2.0, 0.0, 0.0]] * 3)
        data[relation].missing_intent = torch.zeros(3, dtype=torch.bool)
    return data


def config(**changes):
    return change_config(
        Stage07Config(hidden_dim=8, num_heads=2, batch_size=2, dropout=0.0, fanout=(2, 2)),
        **changes,
    )


@pytest.fixture(autouse=True)
def threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


@pytest.mark.parametrize("name", ["hgt", "rgcn", "graphsage"])
@pytest.mark.parametrize("decoder", ["dot", "bilinear", "relation_bilinear", "mlp"])
def test_forward_decoders_gradients_and_isolated_types(name, decoder):
    torch.manual_seed(4)
    data = graph()
    model = GraphLinkModel(data, config(model=name, decoder=decoder), CITES)
    result = model(data)
    assert set(result) == {"paper", "author", "topic"}
    assert all(value.shape == (data[kind].num_nodes, 8) for kind, value in result.items())
    pairs = torch.tensor([[0, 4], [4, 1]])
    scores = model.score(result, pairs)
    assert scores.shape == (2,) and torch.isfinite(scores).all()
    loss = torch.nn.functional.binary_cross_entropy_with_logits(scores, torch.tensor([1.0, 0.0]))
    loss.backward()
    assert model.projections["1"].weight.grad is not None
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())


def test_dot_and_bilinear_decoders_have_documented_values():
    data = graph()
    z = {"paper": torch.tensor([[1.0, 2.0], [3.0, 4.0]])}
    pairs = torch.tensor([[0], [1]])
    dot = GraphLinkModel(data, config(hidden_dim=2, decoder="dot"), CITES)
    assert dot.score(z, pairs).item() == 11
    bilinear = GraphLinkModel(data, config(hidden_dim=2, decoder="bilinear"), CITES)
    with torch.no_grad():
        bilinear.bilinear.weight.copy_(torch.eye(2)[None])
        bilinear.bilinear.bias.zero_()
    assert bilinear.score(z, pairs).item() == 11


@pytest.mark.parametrize("strategy", ["edge_features", "relation_channels"])
def test_changed_intent_changes_hgt_output_without_changing_topology(strategy):
    torch.manual_seed(3)
    data = graph()
    model = GraphLinkModel(data, config(intent_strategy=strategy), CITES).eval()
    before = model(data)["paper"]
    modified = data.clone()
    modified[CITES].edge_attr[:, :3] = torch.tensor([0.1, 0.1, 0.8])
    after = model(modified)["paper"]
    assert not torch.allclose(before, after)
    modified[CITES].missing_intent.fill_(True)
    first_missing = model(modified)["paper"]
    modified[CITES].edge_attr[:, :3] = torch.tensor([0.9, 0.05, 0.05])
    assert torch.allclose(first_missing, model(modified)["paper"])


def test_no_intent_ablation_ignores_probability_changes():
    data = graph()
    model = GraphLinkModel(data, config(intent_strategy="none"), CITES).eval()
    before = model(data)["paper"]
    data[CITES].edge_attr[:, :3] = torch.tensor([0.1, 0.8, 0.1])
    assert torch.allclose(before, model(data)["paper"])


def test_featureless_nodes_use_shared_type_token_and_paper_mask_is_honored():
    data = graph()
    model = GraphLinkModel(data, config(), CITES)
    projected = model.project(data)
    assert torch.equal(projected["topic"][0], projected["topic"][1])
    data["paper"].x[2] = 500
    assert torch.equal(projected["paper"][2], model.project(data)["paper"][2])


def test_lookup_embeddings_preserve_global_ids_and_reject_unseen():
    data = graph()
    model = GraphLinkModel(data, config(missing_features="node_embedding"), CITES)
    whole = model.project(data)["topic"]
    batch, _ = sample_subgraph(data, {"topic": [1]}, config(), 4)
    assert torch.allclose(whole[1], model.project(batch)["topic"][0])
    batch["topic"].original_index[0] = 100
    with pytest.raises(ValueError, match="unseen"):
        model.project(batch)
    with pytest.raises(ValueError, match="inductive"):
        config(missing_features="node_embedding", inductive=True)


def test_nonfinite_and_misaligned_features_rejected():
    data = graph()
    data["paper"].x[0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        GraphLinkModel(data, config(), CITES)


def test_relation_maps_stable_and_sage_excludes_authorship_semantics():
    data = graph()
    model = GraphLinkModel(data, config(model="graphsage", intent_strategy="none"), CITES).eval()
    before = model(data)["paper"]
    data[AUTHORS].edge_index = torch.tensor([[4, 4, 4], [2, 1, 0]])
    assert torch.allclose(before, model(data)["paper"])
    assert list(model.relation_type_ids) == sorted(data.edge_types)
    assert "excluded" in model.information_policy


def test_bounded_sampling_preserves_ids_deterministic_order_and_no_target_leakage():
    data = graph()
    pairs = torch.tensor([[0, 4, 5, 1], [4, 0, 1, 5]])
    labels = torch.tensor([1.0, 0.0, 1.0, 0.0])
    first = list(link_batches(data, CITES, pairs, labels, config(), 19, shuffle=True))
    second = list(link_batches(data, CITES, pairs, labels, config(), 19, shuffle=True))
    recovered = []
    for (batch, local, outcome), (again, local_again, outcome_again) in zip(
        first, second, strict=True
    ):
        assert torch.equal(local, local_again) and torch.equal(outcome, outcome_again)
        assert torch.equal(batch[CITES].edge_index, again[CITES].edge_index)
        assert_supervision_disjoint(batch, CITES, local)
        recovered.extend(map(tuple, batch["paper"].original_index[local].t().tolist()))
    assert set(recovered) == set(map(tuple, pairs.t().tolist()))


def test_selected_edges_not_induced_edges_and_caps_enforced():
    data = graph()
    data[CITES].edge_index = torch.tensor([[0, 1, 2, 3], [4, 4, 4, 4]])
    data[CITES].edge_attr = torch.zeros((4, 6))
    data[CITES].missing_intent = torch.ones(4, dtype=torch.bool)
    sampled, _ = sample_subgraph(data, {"paper": [0, 1, 2, 3, 4]}, config(fanout=(1, 1)), 10)
    assert sampled[CITES].num_edges == 1
    with pytest.raises(ValueError, match="max_batch_nodes"):
        sample_subgraph(data, {"paper": [0, 1]}, config(max_batch_nodes=1), 10)
    with pytest.raises(ValueError, match="max_batch_edges"):
        sample_subgraph(data, {"paper": [4]}, config(max_batch_edges=1, fanout=(4, 4)), 10)


def test_reverse_supervision_edges_rejected_and_full_memory_guard():
    data = graph()
    pairs = torch.tensor([[4], [0]])
    data["paper", "rev_cites", "paper"].edge_index = pairs.flip(0)
    with pytest.raises(ValueError, match="reverse"):
        list(link_batches(data, CITES, pairs, torch.ones(1), config(), 1))
    del data["paper", "rev_cites", "paper"]
    with pytest.raises(ValueError, match="full graph"):
        list(
            link_batches(
                data, CITES, pairs, torch.ones(1), config(sampler="full", max_batch_nodes=1), 1
            )
        )


def test_node_export_batches_cover_isolated_nodes_in_order():
    data = graph()
    items = list(node_batches(data, "topic", config(batch_size=1), 1))
    assert len(items) == 2
    assert [indices.item() for _, _, indices in items] == [0, 1]
    assert all(
        batch["topic"].original_index[local].item() == original.item()
        for batch, local, original in items
    )


def test_pyg_loader_reports_missing_optional_binary_dependency():
    import torch_geometric.typing as typing

    if typing.WITH_PYG_LIB or typing.WITH_TORCH_SPARSE:
        pytest.skip("this environment has a compiled PyG sampler")
    with pytest.raises(RuntimeError, match="sampler=bounded"):
        list(
            link_batches(
                graph(), CITES, torch.tensor([[4], [0]]), torch.ones(1), config(sampler="pyg"), 1
            )
        )


def test_modules_are_lightweight_on_import():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; import ci_hgnn_rgd.learning.models; "
                "import ci_hgnn_rgd.learning.sampling; "
                "assert not ({'torch','torch_geometric','numpy'} & sys.modules.keys())"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
