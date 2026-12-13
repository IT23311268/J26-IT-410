"""Link scores on fixed candidate sets, with query-level uncertainty.

These metrics assess recorded links against sampled unobserved pairs. They are
not estimates of deployment prevalence or evidence of research-gap validity.
Scientific libraries are imported only when a metric is actually calculated.
"""

from collections import defaultdict


def _array(value):
    import numpy as np

    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def validate_evaluation(pairs, labels, scores):
    import numpy as np

    pairs, labels, scores = _array(pairs), _array(labels), _array(scores)
    if pairs.ndim != 2 or pairs.shape[0] != 2 or not np.issubdtype(pairs.dtype, np.integer):
        raise ValueError("candidate pairs must be integer [2,N] indices")
    if labels.ndim != 1 or scores.ndim != 1 or pairs.shape[1] != len(labels):
        raise ValueError("candidate pair, label, and score alignment mismatch")
    if len(scores) != len(labels) or not len(labels):
        raise ValueError("evaluation requires aligned nonempty labels and scores")
    if np.any(pairs < 0) or not np.isfinite(scores).all():
        raise ValueError("negative indices or non-finite scores")
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("link labels must be binary")
    if len({tuple(pair) for pair in pairs.T}) != pairs.shape[1]:
        raise ValueError("duplicate candidate pairs invalidate the ranking protocol")
    return pairs, labels.astype(np.int64), scores.astype(np.float64)


def _binary(labels, scores):
    from sklearn.metrics import average_precision_score, roc_auc_score

    positives = int(labels.sum())
    negatives = int(len(labels) - positives)
    return {
        "average_precision": (
            float(average_precision_score(labels, scores)) if positives else None
        ),
        "roc_auc": float(roc_auc_score(labels, scores)) if positives and negatives else None,
        "samples": int(len(labels)),
        "positives": positives,
        "sampled_non_edges": negatives,
        "negative_to_positive_ratio": negatives / positives if positives else None,
        "positive_fraction_in_candidate_set": positives / len(labels),
    }


def _query_indices(pairs):
    groups = defaultdict(list)
    for index, source in enumerate(pairs[0]):
        groups[int(source)].append(index)
    return groups


def _query_rankings(pairs, labels, scores, ks):
    import numpy as np

    values = []
    groups = _query_indices(pairs)
    for source, indices in sorted(groups.items()):
        indices = np.asarray(indices)
        actual, predicted = labels[indices], scores[indices]
        positives = int(actual.sum())
        if positives == 0 or positives == len(actual):
            continue
        # Conservative ties do not benefit positives or use arbitrary node IDs.
        ordering = np.lexsort((pairs[1, indices], actual, -predicted))
        ordered = actual[ordering]
        first = int(np.flatnonzero(ordered)[0]) + 1
        item = {"source": source, "reciprocal_rank": 1.0 / first}
        for k in ks:
            effective_k = min(k, len(ordered))
            retrieved = int(ordered[:effective_k].sum())
            item[f"precision_at_{k}"] = retrieved / effective_k
            item[f"recall_at_{k}"] = retrieved / positives
            item[f"hits_at_{k}"] = float(retrieved > 0)
        values.append(item)
    return groups, values


def evaluate_scores(pairs, labels, scores, ks=(1, 5, 10), bootstrap_samples=0, seed=42):
    """Report AP/AUC and source-query ranking on the supplied candidate pairs.

    Ranking omits queries without both positive and sampled negative candidates.
    The exclusion-universe audit belongs to the accompanying sampling manifest;
    this function cannot independently verify that unknown positives were filtered.
    """
    import numpy as np

    if not ks or any(type(k) is not int or k < 1 for k in ks):
        raise ValueError("ranking K values must be positive integers")
    if type(bootstrap_samples) is not int or not 0 <= bootstrap_samples <= 10000:
        raise ValueError("bootstrap_samples must be between 0 and 10000")
    ks = tuple(sorted(set(ks)))
    pairs, labels, scores = validate_evaluation(pairs, labels, scores)
    result = _binary(labels, scores)
    groups, rankings = _query_rankings(pairs, labels, scores, ks)
    metric_names = ["reciprocal_rank"] + [
        f"{metric}_at_{k}" for k in ks for metric in ("precision", "recall", "hits")
    ]
    ranking = {
        "mean_reciprocal_rank": (
            float(np.mean([v["reciprocal_rank"] for v in rankings])) if rankings else None
        ),
        "eligible_queries": len(rankings),
        "total_queries": len(groups),
        "query_coverage": len(rankings) / len(groups),
        "omitted_queries_reason": "requires at least one positive and one sampled non-edge",
    }
    for name in metric_names[1:]:
        ranking[name] = float(np.mean([v[name] for v in rankings])) if rankings else None
    result["ranking"] = ranking
    result["protocol"] = {
        "query_unit": "source_node",
        "candidate_universe": "fixed_supplied_pairs_grouped_by_source",
        "full_node_ranking": False,
        "tie_handling": "descending_score_then_negatives_before_positives_conservative",
        "precision_denominator": "min(K, query_candidate_count)",
        "known_positive_filtering": "verify_against_negative_sampling_manifest",
        "negative_semantics": "sampled_unobserved_pairs_not_confirmed_false_links",
        "score_semantics": "relative_uncalibrated_scores",
    }
    if bootstrap_samples:
        rng = np.random.default_rng(seed)
        indices_by_query = [np.asarray(indices) for indices in groups.values()]
        samples = {"average_precision": [], "roc_auc": [], "mean_reciprocal_rank": []}
        eligible_by_source = {v["source"]: v["reciprocal_rank"] for v in rankings}
        sources = list(groups)
        if len(sources) >= 2:
            for _ in range(bootstrap_samples):
                selected = rng.integers(0, len(sources), size=len(sources))
                index = np.concatenate([indices_by_query[i] for i in selected])
                binary = _binary(labels[index], scores[index])
                for name in ("average_precision", "roc_auc"):
                    if binary[name] is not None:
                        samples[name].append(binary[name])
                reciprocal = [
                    eligible_by_source[sources[i]]
                    for i in selected
                    if sources[i] in eligible_by_source
                ]
                if reciprocal:
                    samples["mean_reciprocal_rank"].append(float(np.mean(reciprocal)))
        result["bootstrap"] = {
            "unit": "source_query",
            "seed": seed,
            "requested_replicates": bootstrap_samples,
            "confidence_level": 0.95,
            "status": "MEASURED" if len(sources) >= 2 else "INSUFFICIENT_QUERIES",
            "intervals": {
                name: {
                    "lower": float(np.quantile(values, 0.025)) if values else None,
                    "upper": float(np.quantile(values, 0.975)) if values else None,
                    "valid_replicates": len(values),
                }
                for name, values in samples.items()
            },
            "limitation": "source-query resampling does not remove graph dependence",
        }
    return result


def grouped_metrics(pairs, labels, scores, source_groups, *, ks=(1, 5, 10)):
    """Stratify by source metadata, e.g. field, year, or declared cold-start cohort."""
    import numpy as np

    pairs, labels, scores = validate_evaluation(pairs, labels, scores)
    groups = defaultdict(list)
    for i, source in enumerate(pairs[0]):
        value = source_groups.get(int(source), "unknown")
        names = value if isinstance(value, (list, tuple, set)) else [value]
        for name in sorted(set(map(str, names))):
            groups[name].append(i)
    return {
        name: evaluate_scores(pairs[:, indices], labels[indices], scores[indices], ks=ks)
        for name, values in sorted(groups.items())
        if len(indices := np.asarray(values))
    }


def paired_comparison(pairs, labels, scores_a, scores_b, *, bootstrap_samples=1000, seed=42):
    """Paired source-query bootstrap AP difference; no unqualified significance claim."""
    import numpy as np

    pairs, labels, scores_a = validate_evaluation(pairs, labels, scores_a)
    _, _, scores_b = validate_evaluation(pairs, labels, scores_b)
    if type(bootstrap_samples) is not int or not 1 <= bootstrap_samples <= 10000:
        raise ValueError("bootstrap_samples must be between 1 and 10000")
    first, second = _binary(labels, scores_a), _binary(labels, scores_b)
    if first["average_precision"] is None:
        raise ValueError("paired AP comparison requires positive labels")
    groups = list(_query_indices(pairs).values())
    rng = np.random.default_rng(seed)
    differences = []
    if len(groups) >= 2:
        for _ in range(bootstrap_samples):
            index = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
            a, b = _binary(labels[index], scores_a[index]), _binary(labels[index], scores_b[index])
            if a["average_precision"] is not None:
                differences.append(a["average_precision"] - b["average_precision"])
    return {
        "metric": "average_precision_a_minus_b",
        "difference": first["average_precision"] - second["average_precision"],
        "unit": "source_query",
        "seed": seed,
        "valid_replicates": len(differences),
        "lower": float(np.quantile(differences, 0.025)) if differences else None,
        "upper": float(np.quantile(differences, 0.975)) if differences else None,
        "confidence_level": 0.95,
        "status": "MEASURED" if differences else "INSUFFICIENT_QUERIES",
        "significance_claim": False,
    }


def summarize_seeds(records, metric="average_precision"):
    """Aggregate actual seed runs without treating a single run as a variance estimate."""
    import numpy as np

    if not records or len({r["seed"] for r in records}) != len(records):
        raise ValueError("provide nonempty records with distinct random seeds")
    values = [r[metric] for r in records if r.get(metric) is not None]
    if not values or not np.isfinite(values).all():
        raise ValueError("no finite measured seed metrics")
    return {
        "metric": metric,
        "seeds": [r["seed"] for r in records],
        "measured_runs": len(values),
        "mean": float(np.mean(values)),
        "sample_standard_deviation": float(np.std(values, ddof=1)) if len(values) > 1 else None,
        "variance_status": "MEASURED" if len(values) > 1 else "SINGLE_SEED_NOT_ESTIMABLE",
    }
