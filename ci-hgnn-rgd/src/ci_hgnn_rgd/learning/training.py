"""Bounded Stage 07 training with validation-only checkpoint selection."""

import json
import logging
import random
import time
from datetime import UTC, datetime
from pathlib import Path

from ..data.manifests import atomic_json
from ..data.provenance import file_sha256
from ..graph.workflow import publish_directory
from ..pipeline import fingerprint
from .ablation import apply_ablation
from .artifacts import environment, file_checksums, load_state, new_run, save_state, save_tensors
from .config import change_config

LOGGER = logging.getLogger(__name__)


def seed_everything(seed, threads=2):
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True, warn_only=True)


def device_for(config):
    import torch

    device = config.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    if config.mixed_precision and device != "cuda":
        raise ValueError("mixed precision is supported only on CUDA in Stage 07")
    return device


def resource_estimate(data, config):
    feature_bytes = sum(v.numel() * v.element_size() for s in data.stores
                        for v in s.values() if hasattr(v, "numel"))
    nodes = sum(data[k].num_nodes for k in data.node_types)
    edges = sum(data[k].edge_index.shape[1] for k in data.edge_types)
    sampled_nodes = nodes if config.sampler == "full" else min(nodes, config.max_batch_nodes)
    sampled_edges = edges if config.sampler == "full" else min(edges, config.max_batch_edges)
    estimate = feature_bytes + (sampled_nodes + sampled_edges) * config.hidden_dim * 4 * 12
    if estimate > config.max_memory_bytes:
        raise ValueError("estimated training tensors exceed memory budget; reduce fanout/batch caps")
    return {"graph_tensor_bytes": feature_bytes, "estimated_working_tensor_bytes": estimate,
            "memory_budget": config.max_memory_bytes, "sampler": config.sampler,
            "semantics": "conservative tensor heuristic, excludes runtime/library overhead"}


def _checkpoint_signature(config, bundle, prepared):
    cfg = config.model_dump(mode="json")
    for key in ("epochs", "output_dir", "export_dir", "report_dir"):
        cfg.pop(key, None)
    return fingerprint({"config": cfg, "graph": bundle.manifest,
                        "split": prepared.manifest, "negatives": prepared.negative_manifest})


def _score(model, data, relation, split, config, device):
    import torch
    from .sampling import link_batches

    model.eval()
    scores = []
    with torch.no_grad():
        for batch, pairs, _ in link_batches(
            data, relation, split["pairs"], split["labels"], config,
            seed=config.split_seed + 1000, shuffle=False
        ):
            z = model(batch.to(device))
            scores.append(model.score(z, pairs.to(device), relation).float().cpu())
    return torch.cat(scores) if scores else torch.empty(0)


def train(config, bundle=None, prepared=None, resume=None):
    import torch
    from safetensors.torch import load_file
    from .data import load_graph, prepare_experiment
    from .metrics import evaluate_scores
    from .models import GraphLinkModel
    from .sampling import link_batches

    bundle = bundle or load_graph(config)
    prepared = prepared or prepare_experiment(bundle, config)
    data, effective = apply_ablation(prepared.data, config)
    # Quick mode changes compute budget only. Split/candidate seeds stay fixed.
    if effective.mode == "quick":
        effective = change_config(effective, epochs=min(effective.epochs, 3))
    seed_everything(effective.seed, effective.cpu_threads)
    device = device_for(effective)
    resources = resource_estimate(data, effective)
    model = GraphLinkModel(data, effective, prepared.relation).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=effective.learning_rate,
                                 weight_decay=effective.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=2)
    scaler = torch.amp.GradScaler("cuda", enabled=effective.mixed_precision)
    signature = _checkpoint_signature(effective, bundle, prepared)
    start_epoch, best, bad_epochs, history = 0, -1.0, 0, []
    parent = None
    best_state = None
    if resume:
        from .artifacts import verify_run
        resume = Path(resume)
        if not resume.name.startswith(".pending-"):
            verify_run(resume)
        state = load_state(resume / "training_state")
        if state["compatibility_sha256"] != signature:
            raise ValueError("resume graph/config/split/negative-set compatibility mismatch")
        if (resume / "evaluations/test.json").exists():
            raise ValueError("cannot resume a run after held-out test evaluation")
        model.load_state_dict(load_file(str(resume / "last_model.safetensors")))
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        start_epoch, best, bad_epochs = state["epoch"], state["best"], state["bad_epochs"]
        history = state["history"]
        best_state = load_file(str(resume / "model.safetensors"))
        parent = resume.name
        if start_epoch >= effective.epochs:
            raise ValueError("resume requires epochs greater than the last completed epoch")
        if bad_epochs >= effective.early_stopping_patience:
            raise ValueError("run already stopped early under the frozen selection policy")
    run_id, pending, final = new_run(config.output_dir)
    started = time.perf_counter()
    synthetic = any(p.get("synthetic", False) for values in bundle.node_records.values()
                    for row in values for p in row.get("provenance", []))
    try:
        for name, value in {
            "model_config": effective.model_dump(mode="json"), "graph_manifest": bundle.manifest,
            "split_manifest": prepared.manifest, "negative_sampling_manifest": prepared.negative_manifest,
            "feature_manifest": bundle.feature_manifest, "temporal_leakage_audit": prepared.audit,
            "environment": environment(), "resource_estimate": resources,
        }.items():
            atomic_json(pending / (name + ".json"), value)
        split_tensors = {f"{s}_{k}": v for s, part in prepared.splits.items() for k, v in part.items()}
        save_tensors(pending / "fixed_candidates.safetensors", split_tensors)
        for epoch in range(start_epoch, effective.epochs):
            seed_everything(effective.seed + epoch, effective.cpu_threads)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            loss_sum, count, steps = 0.0, 0, 0
            train_split = prepared.splits["train"]
            n_batches = (len(train_split["labels"]) + effective.batch_size - 1) // effective.batch_size
            for i, (batch, pairs, labels) in enumerate(link_batches(
                data, prepared.relation, train_split["pairs"], train_split["labels"], effective,
                seed=effective.seed + epoch, shuffle=True
            )):
                batch, pairs, labels = batch.to(device), pairs.to(device), labels.to(device)
                group_start = (i // effective.gradient_accumulation) * effective.gradient_accumulation
                group_batches = min(effective.gradient_accumulation, n_batches - group_start)
                with torch.autocast(device_type=device, enabled=effective.mixed_precision):
                    logits = model.score(model(batch), pairs, prepared.relation)
                    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels)
                if not torch.isfinite(loss):
                    raise ValueError("non-finite training loss")
                scaler.scale(loss / group_batches).backward()
                loss_sum += float(loss.detach()) * len(labels)
                count += len(labels)
                if (i + 1) % effective.gradient_accumulation == 0 or i + 1 == n_batches:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), effective.gradient_clip)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    steps += 1
            dev = prepared.splits["dev"]
            scores = _score(model, data, prepared.relation, dev, effective, device)
            metrics = evaluate_scores(dev["pairs"], dev["labels"], scores,
                                      ks=effective.ranking_ks)
            value = metrics["average_precision"]
            if value is None:
                raise ValueError("validation AP requires positive and negative examples")
            scheduler.step(value)
            history.append({"epoch": epoch + 1, "train_loss": loss_sum / max(count, 1),
                            "dev_average_precision": value, "optimizer_steps": steps,
                            "learning_rate": optimizer.param_groups[0]["lr"]})
            if value > best + effective.min_delta:
                best, bad_epochs = value, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                atomic_json(pending / "validation_metrics.json", metrics)
            else:
                bad_epochs += 1
            save_tensors(pending / "model.safetensors", best_state)
            save_tensors(pending / "last_model.safetensors", model.state_dict())
            save_state(pending / "training_state", {
                "compatibility_sha256": signature, "epoch": epoch + 1, "best": best,
                "bad_epochs": bad_epochs, "history": history,
                "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
            })
            atomic_json(pending / "training_history.json", {"epochs": history})
            LOGGER.info("Stage07 %s epoch %d train_loss=%.5f dev_AP=%.5f", effective.model,
                        epoch + 1, history[-1]["train_loss"], value)
            if bad_epochs >= effective.early_stopping_patience:
                break
        if not (pending / "validation_metrics.json").exists():
            # Resumed run retained the parent best checkpoint.
            atomic_json(pending / "validation_metrics.json", json.loads(
                (Path(resume) / "validation_metrics.json").read_text()))
        manifest = {
            "stage": 7, "schema_version": "stage07-v1", "status": "COMPLETE", "run_id": run_id,
            "created_at": datetime.now(UTC).isoformat(), "model": effective.model,
            "task": effective.task, "relation": list(prepared.relation),
            "graph_version": bundle.manifest["graph_version"], "snapshot_id": bundle.manifest["snapshot_id"],
            "graph_dir": str(bundle.path), "config_sha256": fingerprint(effective),
            "compatibility_sha256": signature, "parent_run": parent,
            "measurement_kind": "synthetic_software_test" if synthetic else
                "real_development_smoke" if effective.mode == "quick" else "real_training",
            "temporal_policy": effective.temporal_policy, "test_labels_used_for_selection": False,
            "test_evaluated": False, "score_semantics": "uncalibrated_link_logit_not_research_gap_score",
            "best_epoch": max(history, key=lambda h: h["dev_average_precision"])["epoch"],
            "epochs_completed": len(history), "runtime_seconds": time.perf_counter() - started,
            "intent_strategy": effective.intent_strategy,
            "intent_observations_in_message_graph": sum(int((~data[k].missing_intent).sum())
                for k in data.edge_types if k[1] == "cites" and "missing_intent" in data[k]),
            "attention_explanation": "HGT attention extraction unsupported; no causal explanation",
            "gap_scoring_executed": False, "artifact_checksums": file_checksums(pending),
        }
        atomic_json(pending / "run_manifest.json", manifest)
        publish_directory(pending, final)
        atomic_json(config.output_dir / "latest.json", {"run_id": run_id, "run_dir": str(final)})
        return {"status": "TRAINED", "run_id": run_id, "run_dir": str(final),
                "validation_average_precision": best, "measurement_kind": manifest["measurement_kind"],
                "test_evaluated": False, "task": effective.task}
    except Exception as error:
        atomic_json(pending / "failure.json", {"error": str(error), "status": "FAILED"})
        raise


def load_trained(path):
    from safetensors.torch import load_file
    from .artifacts import verify_run
    from .config import Stage07Config
    from .data import load_graph, prepare_experiment
    from .models import GraphLinkModel

    path = Path(path)
    manifest = verify_run(path)
    config = Stage07Config.model_validate(json.loads((path / "model_config.json").read_text()))
    config = change_config(config, graph_version=manifest["graph_version"])
    bundle = load_graph(config)
    prepared = prepare_experiment(bundle, config)
    fixed = load_file(str(path / "fixed_candidates.safetensors"))
    import torch
    for name, part in prepared.splits.items():
        for field, value in part.items():
            if not torch.equal(value, fixed[name + "_" + field]):
                raise ValueError("saved evaluation candidates differ from reconstructed split")
    data, effective = apply_ablation(prepared.data, config)
    seed_everything(config.seed, config.cpu_threads)
    model = GraphLinkModel(data, effective, prepared.relation)
    model.load_state_dict(load_file(str(path / "model.safetensors")))
    return model, data, effective, bundle, prepared, manifest


def evaluate_run(path, split="dev"):
    if split not in {"dev", "test"}:
        raise ValueError("evaluation accepts dev or test only")
    path = Path(path)
    model, data, config, bundle, prepared, manifest = load_trained(path)
    checkpoint_hash = file_sha256(path / "model.safetensors")
    destination = path / "evaluations" / (split + ".json")
    if destination.exists():
        cached = json.loads(destination.read_text())
        if cached["checkpoint_sha256"] != checkpoint_hash:
            raise ValueError("evaluation checkpoint changed after evaluation")
        return cached
    device = device_for(config)
    model.to(device)
    part = prepared.splits[split]
    scores = _score(model, data, prepared.relation, part, config, device)
    from .metrics import evaluate_scores
    metrics = evaluate_scores(part["pairs"], part["labels"], scores, ks=config.ranking_ks,
                              bootstrap_samples=config.bootstrap_samples, seed=config.seed)
    result = {"run_id": manifest["run_id"], "split": split, "metrics": metrics,
              "checkpoint_sha256": checkpoint_hash, "model_selection_frozen": True,
              "measurement_kind": manifest["measurement_kind"], "task": config.task,
              "score_semantics": manifest["score_semantics"]}
    destination.parent.mkdir(parents=True, exist_ok=True)
    save_tensors(destination.with_suffix(".safetensors"), {"pairs": part["pairs"],
                 "labels": part["labels"], "scores": scores})
    atomic_json(destination, result)
    # Evaluations are append-only sidecars; initial training hashes stay immutable.
    return result
