"""Safe non-GNN link baselines using only the supplied message-passing graph."""

import hashlib
import json
from pathlib import Path

NAMES = ("cosine", "common_neighbors", "preferential_attachment", "logistic_regression")


def _array(value):
    import numpy as np

    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


class BaselineModel:
    """Fit/predict API; incompatible feature spaces fail rather than invent cosine scores."""

    def __init__(self, name, data, relation, feature_space_ids=None, seed=42):
        import numpy as np

        if name not in NAMES:
            raise ValueError(f"unknown baseline: {name}")
        self.name, self.data, self.relation, self.seed = name, data, tuple(relation), seed
        self.source_type, _, self.target_type = self.relation
        self.feature_space_ids = feature_space_ids or {}
        self.ns = int(data[self.source_type].num_nodes)
        self.nt = int(data[self.target_type].num_nodes)
        self.source_x = self._features(self.source_type)
        self.target_x = self._features(self.target_type)
        dimensions_match = self.source_x.shape[1] == self.target_x.shape[1]
        same_space = self.source_type == self.target_type or (
            self.feature_space_ids.get(self.source_type) is not None
            and self.feature_space_ids.get(self.source_type)
            == self.feature_space_ids.get(self.target_type)
        )
        self.compatible = bool(dimensions_match and same_space and self.source_x.shape[1])
        if name == "cosine" and not self.compatible:
            raise ValueError("cosine unavailable: source and target lack compatible feature spaces")
        if name == "common_neighbors" and self.source_type != self.target_type:
            raise ValueError("common neighbors unavailable for bipartite target relation")
        edge_index = (
            _array(data[self.relation].edge_index)
            if self.relation in data.edge_types
            else np.zeros((2, 0), dtype=np.int64)
        )
        pairs = sorted({tuple(map(int, pair)) for pair in edge_index.T})
        if any(s < 0 or t < 0 or s >= self.ns or t >= self.nt for s, t in pairs):
            raise ValueError("baseline message graph has invalid endpoint indices")
        self.out_degree, self.in_degree = np.zeros(self.ns), np.zeros(self.nt)
        self.neighbors = {}
        for source, target in pairs:
            self.out_degree[source] += 1
            self.in_degree[target] += 1
            if name == "common_neighbors":
                self.neighbors.setdefault(source, set()).add(target)
                self.neighbors.setdefault(target, set()).add(source)
        self.graph_fingerprint = hashlib.sha256(
            json.dumps([self.relation, self.ns, self.nt, pairs], separators=(",", ":")).encode()
        ).hexdigest()
        self.fitted = False
        self.state = {}

    def _features(self, kind):
        import numpy as np

        storage = self.data[kind]
        raw = storage.get("x")
        if raw is None:
            return np.zeros((int(storage.num_nodes), 0))
        result = _array(raw).astype(np.float64, copy=True)
        if result.ndim != 2 or result.shape[0] != storage.num_nodes:
            raise ValueError("baseline feature alignment mismatch")
        if not np.isfinite(result).all():
            raise ValueError("baseline features contain non-finite values")
        if "has_embedding" in storage:
            result[~_array(storage.has_embedding).astype(bool)] = 0
        if "temporal_eligible" in storage:
            result[~_array(storage.temporal_eligible).astype(bool)] = 0
        return result

    def _pairs(self, pairs):
        import numpy as np

        result = _array(pairs)
        if result.ndim != 2 or result.shape[0] != 2:
            raise ValueError("baseline pairs must have shape [2,N]")
        if not np.issubdtype(result.dtype, np.integer):
            raise ValueError("baseline endpoint indices must be integers")
        if np.any(result < 0) or np.any(result[0] >= self.ns) or np.any(result[1] >= self.nt):
            raise ValueError("baseline endpoint exceeds node type bounds")
        return result

    def _pair_features(self, pairs):
        import numpy as np

        pairs = self._pairs(pairs)
        source, target = pairs
        out, incoming = self.out_degree[source], self.in_degree[target]
        columns = [np.log1p(out), np.log1p(incoming), np.log1p(out * incoming)]
        cosine, distance, dot, source_norm, target_norm = (np.zeros(len(source)) for _ in range(5))
        # Bound temporary scientific-vector materialization independently of N.
        for start in range(0, len(source), 1024):
            end = min(start + 1024, len(source))
            a = self.source_x[source[start:end]]
            b = self.target_x[target[start:end]]
            na, nb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
            source_norm[start:end], target_norm[start:end] = na, nb
            if self.compatible:
                product = np.einsum("ij,ij->i", a, b)
                dot[start:end] = product
                cosine[start:end] = np.divide(
                    product, na * nb, out=np.zeros(len(na)), where=(na * nb) > 0
                )
                distance[start:end] = np.linalg.norm(a - b, axis=1)
        columns.extend([np.log1p(source_norm), np.log1p(target_norm)])
        columns.extend([(source_norm > 0).astype(float), (target_norm > 0).astype(float)])
        if self.compatible:
            columns.extend([cosine, distance, dot])
        return np.column_stack(columns), cosine

    def fit(self, train_pairs, labels):
        import numpy as np

        pairs, labels = self._pairs(train_pairs), _array(labels)
        if labels.ndim != 1 or pairs.shape[1] != len(labels) or not len(labels):
            raise ValueError("baseline training label alignment mismatch")
        if not np.isin(labels, [0, 1]).all():
            raise ValueError("baseline training labels must be binary")
        if self.name == "logistic_regression":
            from sklearn.linear_model import LogisticRegression
            from sklearn.preprocessing import StandardScaler

            if len(np.unique(labels)) != 2:
                raise ValueError("logistic regression requires both training classes")
            features, _ = self._pair_features(pairs)
            scaler = StandardScaler().fit(features)
            estimator = LogisticRegression(max_iter=1000, random_state=self.seed)
            estimator.fit(scaler.transform(features), labels)
            self.state = {
                "mean": scaler.mean_.tolist(),
                "scale": scaler.scale_.tolist(),
                "coefficients": estimator.coef_[0].tolist(),
                "intercept": float(estimator.intercept_[0]),
                "training_samples": len(labels),
            }
        self.fitted = True
        return self

    def predict(self, pairs):
        import numpy as np

        if not self.fitted:
            raise ValueError("baseline must be fitted before prediction")
        pairs = self._pairs(pairs)
        source, target = pairs
        if self.name == "preferential_attachment":
            return self.out_degree[source] * self.in_degree[target]
        if self.name == "common_neighbors":
            return np.array(
                [
                    len(self.neighbors.get(s, set()) & self.neighbors.get(t, set()))
                    for s, t in pairs.T
                ],
                dtype=float,
            )
        features, cosine = self._pair_features(pairs)
        if self.name == "cosine":
            return cosine
        scaled = (features - np.asarray(self.state["mean"])) / np.asarray(self.state["scale"])
        return scaled @ np.asarray(self.state["coefficients"]) + self.state["intercept"]

    @property
    def metadata(self):
        return {
            "name": self.name,
            "relation": list(self.relation),
            "score_semantics": "uncalibrated_logit"
            if self.name == "logistic_regression"
            else "uncalibrated_relative_score",
            "feature_source": "supplied_training_message_graph_only",
            "scaler_fit": "training_pairs_only" if self.name == "logistic_regression" else None,
            "common_neighbors_projection": (
                "undirected_unique_neighbors_of_target_relation"
                if self.name == "common_neighbors"
                else None
            ),
            "preferential_attachment": "source_outdegree_times_target_indegree",
            "compatible_vector_spaces": self.compatible,
            "missing_vector_score": "zero_cosine_with_separate_logistic_missingness_indicators",
            "graph_fingerprint": self.graph_fingerprint,
        }

    def save(self, path):
        if not self.fitted:
            raise ValueError("cannot save an unfitted baseline")
        path = Path(path)
        if path.suffix != ".json":
            path = path / "baseline.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as stream:
            json.dump(
                {
                    "schema_version": "stage07-baseline-v1",
                    "name": self.name,
                    "relation": list(self.relation),
                    "seed": self.seed,
                    "feature_space_ids": self.feature_space_ids,
                    "state": self.state,
                    "metadata": self.metadata,
                },
                stream,
                indent=2,
                allow_nan=False,
            )
        return path

    @classmethod
    def load(cls, path, data, relation):
        import numpy as np

        path = Path(path)
        if path.is_dir():
            path = path / "baseline.json"
        if path.stat().st_size > 1024**2:
            raise ValueError("baseline metadata exceeds one MiB")
        content = json.loads(path.read_text(encoding="utf-8"))
        if content.get("schema_version") != "stage07-baseline-v1":
            raise ValueError("unsupported baseline checkpoint")
        if tuple(content["relation"]) != tuple(relation):
            raise ValueError("baseline checkpoint relation mismatch")
        model = cls(content["name"], data, relation, content["feature_space_ids"], content["seed"])
        if model.graph_fingerprint != content["metadata"]["graph_fingerprint"]:
            raise ValueError("baseline checkpoint training graph mismatch")
        state = content["state"]
        if model.name == "logistic_regression":
            dimensions = 10 if model.compatible else 7
            for key in ("mean", "scale", "coefficients"):
                values = np.asarray(state[key])
                if values.shape != (dimensions,) or not np.isfinite(values).all():
                    raise ValueError("invalid baseline checkpoint feature dimensions")
            if np.any(np.asarray(state["scale"]) <= 0) or not np.isfinite(state["intercept"]):
                raise ValueError("invalid baseline checkpoint scale/intercept")
        model.state, model.fitted = state, True
        return model
