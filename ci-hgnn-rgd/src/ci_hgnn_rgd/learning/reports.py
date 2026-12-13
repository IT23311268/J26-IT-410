"""Stage 07 measurements on fixed queries. Training and test access stay separate."""

import csv
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter

from ..data.manifests import atomic_json
from ..data.provenance import file_sha256
from ..graph.inputs import document
from ..graph.workflow import publish_directory
from ..pipeline import fingerprint
from .ablation import apply_ablation
from .artifacts import environment, file_checksums, new_run, save_tensors, verify_run
from .baselines import NAMES, BaselineModel
from .metrics import evaluate_scores, grouped_metrics


def _csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _summary(metrics):
    return {
        key: metrics[key] for key in (
            "samples", "positives", "sampled_non_edges", "negative_to_positive_ratio",
            "average_precision", "roc_auc",
        )
    } | {"mean_reciprocal_rank": metrics["ranking"]["mean_reciprocal_rank"]}


def _protocol(path, config, bundle, prepared):
    atomic_json(path / "split_integrity.json", prepared.manifest)
    atomic_json(path / "temporal_leakage_audit.json", prepared.audit)
    atomic_json(path / "negative_sampling_report.json", prepared.negative_manifest)
    atomic_json(path / "graph_training_profile.json", {
        "graph_version": bundle.manifest["graph_version"],
        "snapshot_id": bundle.manifest["snapshot_id"],
        "feature_manifest": bundle.feature_manifest,
        "task": config.task,
        "temporal_policy": config.temporal_policy,
        "source_graph_statistics": bundle.manifest.get("statistics", {}),
    })


def _measurement(bundle, config):
    synthetic = any(provenance.get("synthetic") for nodes in bundle.node_records.values()
                    for node in nodes for provenance in node.get("provenance", []))
    if synthetic:
        return "synthetic_software_test"
    return "real_development_smoke" if config.mode == "quick" else "real_training"


def run_baselines(bundle, prepared, config, *, split="dev"):
    """Fit on the exact training pairs and evaluate all applicable fixed baselines."""
    import torch

    if split not in {"dev", "test"}:
        raise ValueError("baseline evaluation accepts dev or test only")
    if (prepared.audit.get("status") != "PASSED" or
            prepared.manifest["graph_version"] != bundle.manifest["graph_version"] or
            prepared.manifest["task"] != config.task):
        raise ValueError("baseline comparison requires a matching, audited split")
    data, config = apply_ablation(prepared.data, config)
    train, evaluation = prepared.splits["train"], prepared.splits[split]
    run_id, pending, final = new_run(config.output_dir, "baseline")
    kind = _measurement(bundle, config)
    settings = {
        "run_id": run_id, "measurement_kind": kind, "task": config.task,
        "graph_version": bundle.manifest["graph_version"], "snapshot_id": bundle.manifest["snapshot_id"],
        "split": split, "temporal_policy": config.temporal_policy, "seed": config.seed,
        "candidate_sha256": prepared.manifest["splits"][split]["candidate_sha256"],
    }
    models, rows = {}, []
    predictions = {"pairs": evaluation["pairs"], "labels": evaluation["labels"]}
    try:
        for name in NAMES:
            start = perf_counter()
            try:
                model = BaselineModel(name, data, prepared.relation, seed=config.seed)
            except ValueError as error:
                if "unavailable" not in str(error):
                    raise
                models[name] = {"status": "UNAVAILABLE", "reason": str(error)}
                rows.append({**settings, "model": name, **models[name]})
                continue
            model.fit(train["pairs"], train["labels"])
            train_time = perf_counter() - start
            start = perf_counter()
            scores = model.predict(evaluation["pairs"])
            inference_time = perf_counter() - start
            metrics = evaluate_scores(
                evaluation["pairs"], evaluation["labels"], scores, ks=config.ranking_ks,
                bootstrap_samples=config.bootstrap_samples, seed=config.seed,
            )
            estimates = {"status": "MEASURED", "training_seconds": train_time,
                         "inference_seconds": inference_time}
            models[name] = {**estimates, "metrics": metrics, "inputs": model.metadata}
            rows.append({**settings, "model": name, **estimates, **_summary(metrics)})
            model.save(pending / f"{name}.json")
            predictions[name] = torch.as_tensor(scores)
        save_tensors(pending / f"{split}_scores.safetensors", predictions)
        _protocol(pending, config, bundle, prepared)
        atomic_json(pending / "environment.json", environment())
        atomic_json(pending / "model_config.json", config.model_dump(mode="json"))
        atomic_json(pending / "evaluation_metrics.json", {"settings": settings, "models": models})
        atomic_json(pending / "run_manifest.json", {
            **settings, "stage": 7, "schema_version": "stage07-baselines-v1", "status": "COMPLETE",
            "config_sha256": fingerprint(config), "test_evaluated": split == "test",
            "test_labels_used_for_selection": False, "artifact_checksums": file_checksums(pending),
        })
        publish_directory(pending, final)
    except Exception as error:
        if pending.exists():
            atomic_json(pending / "failure.json", {"status": "FAILED", "error": str(error)})
        raise

    target = config.report_dir / run_id
    target.mkdir(parents=True)
    _protocol(target, config, bundle, prepared)
    _csv(target / "baseline_comparison.csv", rows)
    atomic_json(target / "evaluation_metrics.json", {"settings": settings, "models": models})
    atomic_json(target / "ranking_metrics.json", {
        name: {key: value["metrics"][key] for key in ("ranking", "protocol")}
        for name, value in models.items() if value["status"] == "MEASURED"
    })
    return {**settings, "status": "COMPLETE", "run_dir": str(final),
            "report_dir": str(target), "models": models}


def _curves(path, history, label):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(9, 4), layout="constrained")
    loss, ap = fig.subplots(1, 2)
    for ax, field, name in ((loss, "train_loss", "Training loss"),
                            (ap, "dev_average_precision", "Validation AP")):
        ax.plot([e["epoch"] for e in history], [e[field] for e in history], marker="o")
        ax.set(xlabel="Epoch", ylabel=name)
        ax.grid(alpha=0.2)
    fig.suptitle(label)
    fig.savefig(path / "training_curves.png", dpi=130)


def _cohorts(bundle, prepared):
    """These post-hoc groups never enter training features or model selection."""
    records = bundle.node_records[prepared.relation[0]]
    train = prepared.splits["train"]
    supervised = set(train["pairs"][0, train["labels"] == 1].tolist())
    messaged = set(prepared.data[prepared.relation].edge_index[0].tolist())
    return {
        "field": {i: record.get("categories") or ["unknown"] for i, record in enumerate(records)},
        "year": {i: record.get("publication_year") or "unknown" for i, record in enumerate(records)},
        "cold_start": {i: "seen_target_source" if i in supervised or i in messaged
                       else "unseen_target_source" for i in range(len(records))},
    }


def _verified_evaluation(path, split, prepared, config, manifest):
    import torch
    from safetensors.torch import load_file

    evaluation = path / "evaluations" / f"{split}.json"
    record = document(evaluation)
    score_file = evaluation.with_suffix(".safetensors")
    if (record["run_id"] != manifest["run_id"] or record["split"] != split or
            record["checkpoint_sha256"] != file_sha256(path / "model.safetensors")):
        raise ValueError("evaluation identity or checkpoint mismatch")
    saved = load_file(str(score_file))
    if any(not torch.equal(saved[key], prepared.splits[split][key]) for key in ("pairs", "labels")):
        raise ValueError("evaluation sidecar differs from the frozen candidates")
    observed = evaluate_scores(
        saved["pairs"], saved["labels"], saved["scores"], ks=config.ranking_ks,
        bootstrap_samples=config.bootstrap_samples, seed=config.seed,
    )
    if observed != record["metrics"]:
        raise ValueError("evaluation metrics differ from the saved prediction scores")
    return saved, observed


def _write_notes(path, config, manifest, splits, prepared, env):
    (path / "reproducibility_report.md").write_text(
        f"# Stage 07 · {manifest['run_id']}\n\n"
        f"{manifest['measurement_kind']} · {config.task} · {config.model}\n\n"
        f"Graph `{manifest['graph_version']}` · snapshot `{manifest['snapshot_id']}`\n\n"
        f"Training seed {config.seed}, split seed {config.split_seed}. "
        f"The {config.negative_strategy} sampler used {config.negative_ratio} unobserved "
        "target candidates per positive. The sampling manifest specifies exclusions. "
        "Sampling weights use training messages only. "
        "Fixed source queries use conservative ties.\n\n"
        f"Policy `{config.temporal_policy}`. Model selection used validation AP. "
        f"Best epoch {manifest['best_epoch']}. Reported splits {', '.join(splits)}.\n\n"
        "Field groups overlap when a paper has several categories. "
        "Year and field refer to the source paper. Cold sources have no positive outgoing "
        "target relation in training supervision or the message graph. "
        "This cohort analysis does not demonstrate induction on future nodes.\n\n"
        f"Git revision `{env.get('git_revision')}`. Dirty tree `{env.get('working_tree_dirty')}`. "
        "See the saved environment and model configuration for dependency and hardware details. "
        "Sampling and GPU operations can vary across framework versions and devices.\n",
        encoding="utf-8",
    )
    (path / "stage07_readiness.md").write_text(
        f"# Stage 07 · {config.task}\n\n"
        f"Measurement category `{manifest['measurement_kind']}`. "
        f"Split audit `{prepared.audit['status']}`. "
        f"Held-out evaluation {'recorded' if 'test' in splits else 'pending'}.\n\n"
        f"The training graph contains {manifest['intent_observations_in_message_graph']} "
        "citation observations with linked intent evidence. "
        f"Configured strategy `{manifest['intent_strategy']}`.\n\n"
        + "\n".join(f"- {item}" for item in prepared.audit["limitations"])
        + "\n\nThese are relative link scores. Stage 08 scoring remains outside this run. "
        "Review exported evidence coverage, temporal availability and uncertainty separately.\n",
        encoding="utf-8",
    )


def report_run(path: Path):
    """Render the frozen GNN run. A report never initiates held-out evaluation."""
    from .training import evaluate_run, load_trained

    path = Path(path)
    manifest = verify_run(path)
    if manifest.get("run_id") != path.name or not (path / "model.safetensors").is_file():
        raise ValueError("report requires a versioned GNN checkpoint")
    if not (path / "evaluations/dev.json").exists():
        evaluate_run(path, "dev")
    _, _, config, bundle, prepared, manifest = load_trained(path)
    splits = ["dev"]
    if (path / "evaluations/test.json").exists():
        splits.append("test")
    cohorts = _cohorts(bundle, prepared)
    tables = {name: [] for name in cohorts}
    rows, scores = [], {}
    for split in splits:
        values, metrics = _verified_evaluation(path, split, prepared, config, manifest)
        scores[split] = metrics
        common = {
            "model": config.model, "task": config.task, "measurement_kind": manifest["measurement_kind"],
            "split": split, "seed": config.seed, "temporal_policy": config.temporal_policy,
            "candidate_sha256": prepared.manifest["splits"][split]["candidate_sha256"],
        }
        rows.append({**common, "training_seconds": manifest["runtime_seconds"], **_summary(metrics)})
        for name, mapping in cohorts.items():
            groups = grouped_metrics(values["pairs"], values["labels"], values["scores"],
                                     mapping, ks=config.ranking_ks)
            tables[name].extend({**common, name: k, **_summary(v)} for k, v in groups.items())

    target = config.report_dir / manifest["run_id"]
    if target.exists() and "test" in splits and "test" not in document(target / "evaluation_metrics.json"):
        target = target.with_name(target.name + "-with-test")
    result = {"status": "COMPLETE", "run_id": manifest["run_id"], "report_dir": str(target),
              "measurement_kind": manifest["measurement_kind"], "splits": splits}
    if target.exists():
        if document(target / "evaluation_metrics.json") != scores:
            raise ValueError("existing report differs from saved evaluations")
        return result
    config.report_dir.mkdir(parents=True, exist_ok=True)
    pending = Path(mkdtemp(prefix=".pending-report-", dir=config.report_dir))
    _protocol(pending, config, bundle, prepared)
    atomic_json(pending / "evaluation_metrics.json", scores)
    atomic_json(pending / "ranking_metrics.json", {
        split: {k: metrics[k] for k in ("ranking", "protocol")} for split, metrics in scores.items()
    })
    _csv(pending / "gnn_model_comparison.csv", rows)
    for cohort, records in tables.items():
        _csv(pending / f"per_{cohort}_metrics.csv", records)
    _curves(pending, document(path / "training_history.json")["epochs"],
            f"{config.model} · {config.task} · {manifest['measurement_kind']}")
    _write_notes(pending, config, manifest, splits, prepared, document(path / "environment.json"))
    atomic_json(pending / "report_manifest.json", {**result, "artifact_checksums": file_checksums(pending)})
    publish_directory(pending, target)
    return result
