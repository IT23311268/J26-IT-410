"""Validated, additive Stage 07 settings. Foundation gnn.yaml remains frozen."""

from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, StrictInt, model_validator

from ..config import _read_yaml
from ..data.temporal_integrity import TemporalPolicy, parse_cutoff
from ..schemas import FrozenModel

Positive = Annotated[StrictInt, Field(gt=0)]


class Stage07Config(FrozenModel):
    schema_version: Literal["stage07-v1"] = "stage07-v1"
    graph_root: Path = Path("data/processed/stage06")
    graph_version: str | None = None
    snapshot_id: str | None = None
    output_dir: Path = Path("artifacts/models/gnn")
    export_dir: Path = Path("data/processed/stage07")
    report_dir: Path = Path("artifacts/reports/stage07")
    model: Literal["hgt", "rgcn", "graphsage"] = "hgt"
    task: Literal[
        "citation_link_prediction", "verified_topic_prediction", "authorship_reconstruction"
    ] = "citation_link_prediction"
    temporal_policy: TemporalPolicy = TemporalPolicy.EXPLORATORY_NO_TEMPORAL_CLAIM
    train_cutoff: str | None = None
    dev_cutoff: str | None = None
    test_cutoff: str | None = None
    train_fraction: float = Field(default=0.7, gt=0, lt=1)
    dev_fraction: float = Field(default=0.15, gt=0, lt=1)
    message_fraction: float = Field(default=0.5, gt=0, lt=1)
    negative_ratio: Positive = 1
    negative_strategy: Literal["uniform", "degree"] = "uniform"
    allow_self_loops: bool = False
    max_edges: Positive = 100000
    seed: int = Field(default=42, ge=0, le=2147483647)
    split_seed: int = Field(default=42, ge=0, le=2147483647)
    seeds: tuple[int, ...] = (42,)
    hidden_dim: Positive = 64
    num_layers: int = Field(default=2, ge=2, le=8)
    num_heads: Positive = 4
    num_bases: Positive = 4
    dropout: float = Field(default=0.2, ge=0, lt=1)
    decoder: Literal["dot", "bilinear", "relation_bilinear", "mlp"] = "bilinear"
    intent_strategy: Literal["none", "edge_features", "relation_channels"] = "edge_features"
    missing_features: Literal["type_token", "node_embedding"] = "type_token"
    inductive: bool = False
    include_year: bool = True
    epochs: Positive = 50
    learning_rate: float = Field(default=0.001, gt=0)
    weight_decay: float = Field(default=0.0001, ge=0)
    batch_size: Positive = 128
    gradient_accumulation: Positive = 1
    gradient_clip: float = Field(default=1.0, gt=0)
    early_stopping_patience: Positive = 8
    min_delta: float = Field(default=0.0, ge=0)
    device: Literal["auto", "cpu", "cuda"] = "auto"
    mixed_precision: bool = False
    cpu_threads: Positive = 2
    sampler: Literal["bounded", "pyg", "full"] = "bounded"
    fanout: tuple[Positive, ...] = (10, 10)
    per_relation_fanout: dict[str, tuple[Positive, ...]] = Field(default_factory=dict)
    num_workers: int = Field(default=0, ge=0, le=8)
    pin_memory: bool = False
    max_batch_nodes: Positive = 10000
    max_batch_edges: Positive = 100000
    max_memory_bytes: Positive = 536870912
    loss: Literal["bce_with_logits"] = "bce_with_logits"
    primary_metric: Literal["average_precision"] = "average_precision"
    ranking_ks: tuple[Positive, ...] = (1, 5, 10)
    bootstrap_samples: int = Field(default=0, ge=0, le=2000)
    ablation: Literal[
        "full", "no_intent", "hard_intent", "no_topics", "no_authors",
        "no_investigation", "no_temporal", "citation_only"
    ] = "full"
    ablations: tuple[str, ...] = (
        "full", "no_intent", "hard_intent", "no_topics", "no_authors",
        "no_investigation", "no_temporal", "citation_only",
    )
    comparison_models: tuple[Literal["hgt", "rgcn", "graphsage"], ...] = ("hgt", "rgcn", "graphsage")
    alternative_feature_run: Path | None = None
    mode: Literal["full", "quick"] = "full"
    offline: Literal[True] = True

    @model_validator(mode="after")
    def validate_protocol(self):
        if self.train_fraction + self.dev_fraction >= 1:
            raise ValueError("train and dev fractions must leave a nonempty test fraction")
        if self.hidden_dim % self.num_heads:
            raise ValueError("hidden_dim must be divisible by num_heads")
        if self.inductive and self.missing_features == "node_embedding":
            raise ValueError("per-node lookup embeddings cannot infer unseen inductive nodes")
        if len(self.fanout) != self.num_layers:
            raise ValueError("fanout must have one entry per message-passing layer")
        if any(len(v) != self.num_layers for v in self.per_relation_fanout.values()):
            raise ValueError("per-relation fanout must match num_layers")
        if self.temporal_policy != TemporalPolicy.EXPLORATORY_NO_TEMPORAL_CLAIM:
            cutoffs = [self.train_cutoff, self.dev_cutoff, self.test_cutoff]
            if not all(cutoffs):
                raise ValueError("historical experiments require train/dev/test cutoffs")
            dates = [parse_cutoff(c) for c in cutoffs]
            if dates != sorted(set(dates)):
                raise ValueError("cutoffs must be strictly chronological")
        if not self.seeds or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("seeds must be nonempty and unique")
        if self.sampler == "bounded" and self.num_workers:
            raise ValueError("portable bounded sampler uses one worker; use pyg for workers")
        return self


def change_config(config, **changes):
    return Stage07Config.model_validate({**config.model_dump(mode="python"), **changes})


def load_config(path: Path, root: Path) -> Stage07Config:
    values = _read_yaml(path)
    for name in values.pop("includes", []):
        if Path(name).name != name:
            raise ValueError("Stage 07 includes must be sibling filenames")
        included = _read_yaml(path.parent / name)
        if "includes" in included or values.keys() & included.keys():
            raise ValueError("duplicate or recursive Stage 07 configuration")
        values.update(included)
    config = Stage07Config.model_validate(values)
    paths = {}
    for name in ("graph_root", "output_dir", "export_dir", "report_dir", "alternative_feature_run"):
        value = getattr(config, name)
        if value is None:
            continue
        path = (root / value).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError("Stage 07 paths must remain inside the component root")
        paths[name] = path
    return change_config(config, **paths)
