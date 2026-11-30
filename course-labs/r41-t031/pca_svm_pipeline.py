"""Bounded offline CPU-only PCA projection + Linear SVM pipeline (pure Python stdlib).

Implements:
1. PurePythonPCA: exact covariance eigendecomposition (closed-form 2x2 and general Jacobi)
   with fit / transform / inverse_transform and explicit sign-reversal testing helper.
2. PurePythonLinearSVM: deterministic L2-regularized squared-hinge linear SVM solved via
   dual coordinate descent (LIBLINEAR style) with fixed random seed.
3. Collinear 4-point fixture verification: (-2,-2), (-1,-1), (1,1), (2,2) projected onto
   +/-(1,1)/sqrt(2) and reconstructed within tolerance.
4. Bounded synthetic PCA + SVM pipeline with strict train / validation / test separation.

All synthetic datasets here are strictly for pipeline verification only and are NEVER a
substitute for sklearn.datasets.load_digits or evidence of real-world/clinical performance.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
from typing import Any, Iterable, Sequence

from schema_validator import ValidatedRecord, require_valid_projection_records


DEFAULT_COLLINEAR_FIXTURE_PATH = (
    Path(__file__).resolve().parent / "fixtures" / "collinear_fixture.json"
)
SYNTHETIC_PIPELINE_DISCLAIMER = (
    "Synthetic fixture results are for pipeline verification only, not evidence of "
    "sklearn.datasets.load_digits, real-world, or clinical performance."
)


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _l2_norm(vec: Sequence[float]) -> float:
    return math.sqrt(sum(v * v for v in vec))


def _l2_distance(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def _jacobi_symmetric_eigen(matrix: list[list[float]], max_iter: int = 200, tol: float = 1e-13) -> tuple[list[float], list[list[float]]]:
    """Compute eigenvalues and unit eigenvectors of a small symmetric matrix."""
    d = len(matrix)
    a = [list(row) for row in matrix]
    v = [[1.0 if i == j else 0.0 for j in range(d)] for i in range(d)]

    if d == 1:
        return [a[0][0]], [[1.0]]

    if d == 2:
        a00, a01, a11 = a[0][0], a[0][1], a[1][1]
        trace = a00 + a11
        disc = math.hypot(a00 - a11, 2.0 * a01)
        eig1 = 0.5 * (trace + disc)
        eig2 = 0.5 * (trace - disc)
        theta = 0.5 * math.atan2(2.0 * a01, a00 - a11)
        c = math.cos(theta)
        s = math.sin(theta)
        v1 = [c, s]
        v2 = [-s, c]
        return [eig1, eig2], [v1, v2]

    for _ in range(max_iter * d * d):
        p, q, max_val = 0, 1, 0.0
        for i in range(d):
            for j in range(i + 1, d):
                val = abs(a[i][j])
                if val > max_val:
                    max_val = val
                    p, q = i, j
        if max_val <= tol:
            break

        app, aqq, apq = a[p][p], a[q][q], a[p][q]
        theta = 0.5 * math.atan2(2.0 * apq, aqq - app)
        c = math.cos(theta)
        s = math.sin(theta)

        for k in range(d):
            if k != p and k != q:
                akp, akq = a[k][p], a[k][q]
                a[k][p] = a[p][k] = c * akp - s * akq
                a[k][q] = a[q][k] = s * akp + c * akq

        a[p][p] = c * c * app - 2.0 * c * s * apq + s * s * aqq
        a[q][q] = s * s * app + 2.0 * c * s * apq + c * c * aqq
        a[p][q] = a[q][p] = 0.0

        for k in range(d):
            vkp, vkq = v[k][p], v[k][q]
            v[k][p] = c * vkp - s * vkq
            v[k][q] = s * vkp + c * vkq

    pairs = []
    for idx in range(d):
        vec = [v[row][idx] for row in range(d)]
        norm = _l2_norm(vec) or 1.0
        pairs.append((a[idx][idx], [x / norm for x in vec]))
    pairs.sort(key=lambda item: item[0], reverse=True)
    return [p[0] for p in pairs], [p[1] for p in pairs]


class PurePythonPCA:
    """Deterministic Principal Component Analysis implemented in pure Python."""

    def __init__(self, n_components: int = 1) -> None:
        if n_components < 1:
            raise ValueError("n_components must be >= 1")
        self.n_components = n_components
        self.mean_: list[float] | None = None
        self.components_: list[list[float]] | None = None
        self.explained_variance_: list[float] | None = None
        self.explained_variance_ratio_: list[float] | None = None
        self.n_features_in_: int | None = None

    def fit(self, X: Sequence[Sequence[float]]) -> "PurePythonPCA":
        if len(X) < 2:
            raise ValueError("PCA requires at least 2 samples to estimate sample covariance")
        n_samples = len(X)
        n_features = len(X[0])
        if n_features == 0:
            raise ValueError("PCA input rows must have at least 1 feature")
        if self.n_components > n_features:
            raise ValueError(
                f"n_components={self.n_components} exceeds n_features={n_features}"
            )
        for idx, row in enumerate(X):
            if len(row) != n_features:
                raise ValueError(f"Row {idx} has {len(row)} features, expected {n_features}")
            for val in row:
                if not math.isfinite(val):
                    raise ValueError(f"Non-finite value encountered at row {idx}")

        mean = [sum(row[j] for row in X) / n_samples for j in range(n_features)]
        centered = [[row[j] - mean[j] for j in range(n_features)] for row in X]

        cov = [[0.0] * n_features for _ in range(n_features)]
        denom = float(n_samples - 1)
        for row in centered:
            for i in range(n_features):
                ri = row[i]
                for j in range(i, n_features):
                    cov[i][j] += ri * row[j]
        for i in range(n_features):
            for j in range(i, n_features):
                val = cov[i][j] / denom
                cov[i][j] = val
                cov[j][i] = val

        eigenvalues, eigenvectors = _jacobi_symmetric_eigen(cov)
        eigenvalues = [max(0.0, ev) for ev in eigenvalues]
        total_var = sum(eigenvalues)

        self.n_features_in_ = n_features
        self.mean_ = mean
        self.components_ = [list(vec) for vec in eigenvectors[: self.n_components]]
        self.explained_variance_ = eigenvalues[: self.n_components]
        if total_var > 0.0:
            self.explained_variance_ratio_ = [ev / total_var for ev in self.explained_variance_]
        else:
            self.explained_variance_ratio_ = [0.0 for _ in self.explained_variance_]
        return self

    def _require_fitted(self) -> tuple[list[float], list[list[float]]]:
        if self.mean_ is None or self.components_ is None:
            raise RuntimeError("PurePythonPCA must be fitted before transform/inverse_transform")
        return self.mean_, self.components_

    def transform(self, X: Sequence[Sequence[float]]) -> list[list[float]]:
        mean, components = self._require_fitted()
        projected: list[list[float]] = []
        for idx, row in enumerate(X):
            if len(row) != len(mean):
                raise ValueError(f"Row {idx} has {len(row)} features, expected {len(mean)}")
            centered = [row[j] - mean[j] for j in range(len(mean))]
            projected.append([_dot(centered, comp) for comp in components])
        return projected

    def fit_transform(self, X: Sequence[Sequence[float]]) -> list[list[float]]:
        return self.fit(X).transform(X)

    def inverse_transform(self, Z: Sequence[Sequence[float]]) -> list[list[float]]:
        mean, components = self._require_fitted()
        reconstructed: list[list[float]] = []
        for idx, z_row in enumerate(Z):
            if len(z_row) != len(components):
                raise ValueError(
                    f"Latent row {idx} has {len(z_row)} dims, expected {len(components)}"
                )
            point = list(mean)
            for k, comp in enumerate(components):
                coef = z_row[k]
                for j in range(len(mean)):
                    point[j] += coef * comp[j]
            reconstructed.append(point)
        return reconstructed

    def with_flipped_component_sign(self, component_index: int = 0) -> "PurePythonPCA":
        """Return a copy with one learned component negated to verify sign invariance."""
        mean, components = self._require_fitted()
        if not (0 <= component_index < len(components)):
            raise IndexError(f"component_index {component_index} out of range")
        clone = PurePythonPCA(n_components=self.n_components)
        clone.n_features_in_ = self.n_features_in_
        clone.mean_ = list(mean)
        clone.components_ = [list(c) for c in components]
        clone.components_[component_index] = [-v for v in clone.components_[component_index]]
        clone.explained_variance_ = (
            list(self.explained_variance_) if self.explained_variance_ is not None else None
        )
        clone.explained_variance_ratio_ = (
            list(self.explained_variance_ratio_)
            if self.explained_variance_ratio_ is not None
            else None
        )
        return clone


class PurePythonLinearSVM:
    """Deterministic L2-regularized squared-hinge linear SVM via dual coordinate descent."""

    def __init__(
        self,
        C: float = 1.0,
        max_epochs: int = 250,
        tol: float = 1e-8,
        seed: int = 42,
    ) -> None:
        if C <= 0.0:
            raise ValueError("C must be > 0")
        self.C = float(C)
        self.max_epochs = max_epochs
        self.tol = tol
        self.seed = seed
        self.coef_: list[float] | None = None
        self.intercept_: float = 0.0

    def fit(self, X: Sequence[Sequence[float]], y: Sequence[int]) -> "PurePythonLinearSVM":
        if len(X) != len(y) or len(X) == 0:
            raise ValueError("X and y must be non-empty and of equal length")
        label_set = set(y)
        if not label_set.issubset({0, 1}) or len(label_set) < 2:
            raise ValueError("y must contain both binary classes 0 and 1")

        n_samples = len(X)
        n_features = len(X[0])
        x_aug = [list(row) + [1.0] for row in X]
        y_signed = [1.0 if label == 1 else -1.0 for label in y]
        diag = 1.0 / (2.0 * self.C)
        q_diag = [_dot(row, row) + diag for row in x_aug]

        w_aug = [0.0] * (n_features + 1)
        alpha = [0.0] * n_samples
        rng = random.Random(self.seed)
        indices = list(range(n_samples))

        for _ in range(self.max_epochs):
            rng.shuffle(indices)
            max_pg = 0.0
            for idx in indices:
                xi = x_aug[idx]
                yi = y_signed[idx]
                grad = yi * _dot(w_aug, xi) - 1.0 + diag * alpha[idx]
                pg = min(grad, 0.0) if alpha[idx] == 0.0 else grad
                max_pg = max(max_pg, abs(pg))
                if abs(pg) > 1e-12:
                    alpha_old = alpha[idx]
                    alpha_new = max(0.0, alpha_old - grad / q_diag[idx])
                    delta = alpha_new - alpha_old
                    if delta != 0.0:
                        alpha[idx] = alpha_new
                        scale = delta * yi
                        for j in range(n_features + 1):
                            w_aug[j] += scale * xi[j]
            if max_pg <= self.tol:
                break

        self.coef_ = w_aug[:n_features]
        self.intercept_ = w_aug[n_features]
        return self

    def decision_function(self, X: Sequence[Sequence[float]]) -> list[float]:
        if self.coef_ is None:
            raise RuntimeError("PurePythonLinearSVM must be fitted before prediction")
        return [_dot(row, self.coef_) + self.intercept_ for row in X]

    def predict(self, X: Sequence[Sequence[float]]) -> list[int]:
        return [1 if score >= 0.0 else 0 for score in self.decision_function(X)]

    def score(self, X: Sequence[Sequence[float]], y: Sequence[int]) -> float:
        if len(X) != len(y) or len(y) == 0:
            raise ValueError("X and y must be non-empty and of equal length")
        preds = self.predict(X)
        correct = sum(1 for pred, truth in zip(preds, y) if pred == truth)
        return correct / len(y)


def load_collinear_fixture(path: Path = DEFAULT_COLLINEAR_FIXTURE_PATH) -> dict[str, Any]:
    """Load the literal synthetic collinear 4-point fixture JSON."""
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not payload.get("is_synthetic"):
        raise ValueError("Fixture metadata must explicitly declare is_synthetic=true")
    return payload


def component_alignment_metrics(
    learned: Sequence[float],
    expected_unit: Sequence[float],
) -> dict[str, Any]:
    """Measure alignment of learned unit vector with expected vector up to sign."""
    neg_expected = [-v for v in expected_unit]
    dist_pos = _l2_distance(learned, expected_unit)
    dist_neg = _l2_distance(learned, neg_expected)
    matched_sign = "+" if dist_pos <= dist_neg else "-"
    return {
        "learned_component": list(learned),
        "expected_unit_vector": list(expected_unit),
        "matched_sign": matched_sign,
        "abs_cosine_similarity": abs(_dot(learned, expected_unit)),
        "distance_positive_sign": dist_pos,
        "distance_negative_sign": dist_neg,
        "min_distance_up_to_sign": min(dist_pos, dist_neg),
        "component_norm": _l2_norm(learned),
    }


def verify_collinear_projection(
    records: Iterable[dict[str, Any]],
    *,
    expected_unit_vector: tuple[float, float] = (
        1.0 / math.sqrt(2.0),
        1.0 / math.sqrt(2.0),
    ),
) -> dict[str, Any]:
    """Validate (record_id, x1, x2) records, project to 1D PCA, and reconstruct."""
    validated: list[ValidatedRecord] = require_valid_projection_records(records)
    points = [[rec.x1, rec.x2] for rec in validated]

    pca = PurePythonPCA(n_components=1).fit(points)
    projections = pca.transform(points)
    reconstructed = pca.inverse_transform(projections)

    pca_flipped = pca.with_flipped_component_sign(0)
    projections_flipped = pca_flipped.transform(points)
    reconstructed_flipped = pca_flipped.inverse_transform(projections_flipped)

    max_err = max(
        abs(rec_pt[j] - orig_pt[j])
        for orig_pt, rec_pt in zip(points, reconstructed)
        for j in range(2)
    )
    max_err_flipped = max(
        abs(rec_pt[j] - orig_pt[j])
        for orig_pt, rec_pt in zip(points, reconstructed_flipped)
        for j in range(2)
    )
    rmse = math.sqrt(
        sum(
            (rec_pt[j] - orig_pt[j]) ** 2
            for orig_pt, rec_pt in zip(points, reconstructed)
            for j in range(2)
        )
        / (2 * len(points))
    )

    assert pca.mean_ is not None
    assert pca.components_ is not None
    assert pca.explained_variance_ratio_ is not None

    alignment = component_alignment_metrics(pca.components_[0], expected_unit_vector)
    alignment_flipped = component_alignment_metrics(
        pca_flipped.components_[0], expected_unit_vector
    )

    return {
        "data_origin": "synthetic",
        "is_synthetic": True,
        "pipeline_verification_only": True,
        "disclaimer": SYNTHETIC_PIPELINE_DISCLAIMER,
        "record_ids": [rec.record_id for rec in validated],
        "input_points": points,
        "mean": list(pca.mean_),
        "learned_component": list(pca.components_[0]),
        "flipped_component": list(pca_flipped.components_[0]),
        "explained_variance_ratio_1d": pca.explained_variance_ratio_[0],
        "component_alignment": alignment,
        "flipped_component_alignment": alignment_flipped,
        "projections_1d": [row[0] for row in projections],
        "projections_1d_flipped": [row[0] for row in projections_flipped],
        "reconstructed_points": reconstructed,
        "reconstructed_points_flipped": reconstructed_flipped,
        "max_abs_reconstruction_error": max_err,
        "max_abs_reconstruction_error_flipped": max_err_flipped,
        "reconstruction_rmse": rmse,
    }


def assert_collinear_projection_matches(
    actual: dict[str, Any],
    *,
    expected_points: Sequence[Sequence[float]],
    expected_unit_vector: Sequence[float] = (
        1.0 / math.sqrt(2.0),
        1.0 / math.sqrt(2.0),
    ),
    expected_mean: Sequence[float] = (0.0, 0.0),
    tol: float = 1e-9,
) -> None:
    """Assert concrete collinear PCA fixture expectations; raises AssertionError on mismatch."""
    for j in range(2):
        actual_mean_j = actual["mean"][j]
        if abs(actual_mean_j - expected_mean[j]) > tol:
            raise AssertionError(
                f"Mean coordinate {j} mismatch: expected {expected_mean[j]}, got {actual_mean_j}"
            )

    alignment = component_alignment_metrics(actual["learned_component"], expected_unit_vector)
    if alignment["min_distance_up_to_sign"] > tol:
        raise AssertionError(
            f"Learned component {actual['learned_component']} does not match "
            f"+/-{list(expected_unit_vector)} within tol={tol} "
            f"(min_distance={alignment['min_distance_up_to_sign']})"
        )

    if abs(actual["explained_variance_ratio_1d"] - 1.0) > tol:
        raise AssertionError(
            "Expected 1D explained variance ratio 1.0 for collinear points, "
            f"got {actual['explained_variance_ratio_1d']}"
        )

    for key in ("reconstructed_points", "reconstructed_points_flipped"):
        reconstructed = actual[key]
        if len(reconstructed) != len(expected_points):
            raise AssertionError(
                f"{key} length mismatch: expected {len(expected_points)}, got {len(reconstructed)}"
            )
        for idx, (exp_pt, act_pt) in enumerate(zip(expected_points, reconstructed)):
            for coord_idx in range(2):
                diff = abs(act_pt[coord_idx] - exp_pt[coord_idx])
                if diff > tol:
                    raise AssertionError(
                        f"{key}[{idx}][{coord_idx}] mismatch: expected {exp_pt[coord_idx]}, "
                        f"got {act_pt[coord_idx]} (diff={diff} > tol={tol})"
                    )


@dataclass(frozen=True)
class SyntheticSplitData:
    """Explicitly labeled synthetic split data for bounded PCA + SVM verification."""

    metadata: dict[str, Any]
    train_records: list[dict[str, Any]]
    train_labels: dict[str, int]
    validation_records: list[dict[str, Any]]
    validation_labels: dict[str, int]
    test_records: list[dict[str, Any]]
    test_labels: dict[str, int]


def generate_synthetic_pca_svm_splits(
    *,
    seed: int = 42,
    n_train_per_class: int = 12,
    n_val_per_class: int = 6,
    n_test_per_class: int = 6,
) -> SyntheticSplitData:
    """Generate small CPU-only fixed-seed synthetic 2D splits with disjoint record_ids."""
    rng = random.Random(seed)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)

    def _build_split(split_name: str, per_class: int) -> tuple[list[dict[str, Any]], dict[str, int]]:
        records: list[dict[str, Any]] = []
        labels: dict[str, int] = {}
        idx = 0
        for cls_label, center in ((0, -2.0), (1, 2.0)):
            for _ in range(per_class):
                along = center * math.sqrt(2.0) + rng.gauss(0.0, 0.55)
                perp = rng.gauss(0.0, 0.25)
                x1 = round(along * inv_sqrt2 - perp * inv_sqrt2, 6)
                x2 = round(along * inv_sqrt2 + perp * inv_sqrt2, 6)
                rid = f"syn-{split_name}-{idx:02d}"
                records.append({"record_id": rid, "x1": x1, "x2": x2})
                labels[rid] = cls_label
                idx += 1
        return records, labels

    train_records, train_labels = _build_split("train", n_train_per_class)
    val_records, val_labels = _build_split("val", n_val_per_class)
    test_records, test_labels = _build_split("test", n_test_per_class)

    metadata = {
        "data_origin": "synthetic",
        "is_synthetic": True,
        "pipeline_verification_only": True,
        "real_dataset_substitute": False,
        "disclaimer": SYNTHETIC_PIPELINE_DISCLAIMER,
        "seed": seed,
        "schema_fields": ["record_id", "x1", "x2"],
        "split_sizes": {
            "train": len(train_records),
            "validation": len(val_records),
            "test": len(test_records),
        },
    }
    return SyntheticSplitData(
        metadata=metadata,
        train_records=train_records,
        train_labels=train_labels,
        validation_records=val_records,
        validation_labels=val_labels,
        test_records=test_records,
        test_labels=test_labels,
    )


def _extract_aligned_features_and_labels(
    records: Sequence[dict[str, Any]],
    labels_by_id: dict[str, int],
    split_name: str,
) -> tuple[list[str], list[list[float]], list[int]]:
    validated = require_valid_projection_records(records)
    ids: list[str] = []
    features: list[list[float]] = []
    labels: list[int] = []
    for rec in validated:
        if rec.record_id not in labels_by_id:
            raise ValueError(
                f"Split '{split_name}' missing binary label for record_id {rec.record_id!r}"
            )
        ids.append(rec.record_id)
        features.append([rec.x1, rec.x2])
        labels.append(labels_by_id[rec.record_id])
    return ids, features, labels


def run_synthetic_pca_svm_pipeline(
    splits: SyntheticSplitData | None = None,
    *,
    seed: int = 42,
    candidate_cs: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0),
) -> dict[str, Any]:
    """Run leak-free PCA(1D) + LinearSVM with explicit train/validation/test separation."""
    if splits is None:
        splits = generate_synthetic_pca_svm_splits(seed=seed)

    if not splits.metadata.get("is_synthetic"):
        raise ValueError("Splits metadata must explicitly mark is_synthetic=True")

    train_ids, x_train, y_train = _extract_aligned_features_and_labels(
        splits.train_records, splits.train_labels, "train"
    )
    val_ids, x_val, y_val = _extract_aligned_features_and_labels(
        splits.validation_records, splits.validation_labels, "validation"
    )
    test_ids, x_test, y_test = _extract_aligned_features_and_labels(
        splits.test_records, splits.test_labels, "test"
    )

    train_set, val_set, test_set = set(train_ids), set(val_ids), set(test_ids)
    if (train_set & val_set) or (train_set & test_set) or (val_set & test_set):
        raise ValueError("Train, validation, and test record_id sets must be strictly disjoint")

    # Fit PCA strictly on training data only.
    pca = PurePythonPCA(n_components=1).fit(x_train)
    z_train = pca.transform(x_train)
    z_val = pca.transform(x_val)
    z_test = pca.transform(x_test)

    # Select regularization C strictly on validation accuracy only.
    validation_search: list[dict[str, float]] = []
    best_c = candidate_cs[0]
    best_val_acc = -1.0
    best_model: PurePythonLinearSVM | None = None

    for c_val in candidate_cs:
        model = PurePythonLinearSVM(C=c_val, seed=seed).fit(z_train, y_train)
        val_acc = model.score(z_val, y_val)
        train_acc = model.score(z_train, y_train)
        validation_search.append(
            {
                "C": float(c_val),
                "train_accuracy": train_acc,
                "validation_accuracy": val_acc,
            }
        )
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_c = float(c_val)
            best_model = model

    assert best_model is not None
    # Single held-out test evaluation after model selection is complete.
    test_accuracy = best_model.score(z_test, y_test)
    train_accuracy_best = best_model.score(z_train, y_train)

    assert pca.mean_ is not None
    assert pca.components_ is not None
    assert pca.explained_variance_ratio_ is not None
    assert best_model.coef_ is not None

    return {
        "data_origin": "synthetic",
        "is_synthetic": True,
        "pipeline_verification_only": True,
        "real_dataset_substitute": False,
        "disclaimer": SYNTHETIC_PIPELINE_DISCLAIMER,
        "seed": seed,
        "split_disjoint_verified": True,
        "split_sizes": {
            "train": len(train_ids),
            "validation": len(val_ids),
            "test": len(test_ids),
        },
        "pca_fit_scope": "train_only",
        "pca_mean_train": list(pca.mean_),
        "pca_component_train": list(pca.components_[0]),
        "pca_explained_variance_ratio_train": pca.explained_variance_ratio_[0],
        "validation_model_selection": validation_search,
        "selected_C": best_c,
        "train_accuracy": train_accuracy_best,
        "validation_accuracy": best_val_acc,
        "test_accuracy": test_accuracy,
        "svm_coef_1d": list(best_model.coef_),
        "svm_intercept": best_model.intercept_,
    }
