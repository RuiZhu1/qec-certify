"""A small logistic model for predicting Relay-BP nonconvergence from syndrome features."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata

MODEL_FEATURES = ("syndrome_weight", "active_edges", "mean_degree")


@dataclass(frozen=True)
class HardnessLogisticModel:
    mean: np.ndarray
    scale: np.ndarray
    coefficients: np.ndarray
    intercept: float
    threshold: float
    selection_rule: str = "balanced_accuracy"
    max_false_positive_rate: float | None = None
    fpr_budget_met: bool | None = None

    @property
    def feature_names(self) -> tuple[str, ...]:
        return MODEL_FEATURES

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        features = np.asarray(features, dtype=float)
        normalized = (features - self.mean) / self.scale
        return expit(self.intercept + normalized @ self.coefficients)

    def predict_hard(self, features: np.ndarray) -> np.ndarray:
        return self.predict_proba(features) >= self.threshold

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "feature_names": list(MODEL_FEATURES),
            "mean": self.mean.tolist(),
            "scale": self.scale.tolist(),
            "coefficients": self.coefficients.tolist(),
            "intercept": self.intercept,
            "threshold": self.threshold,
            "selection_rule": self.selection_rule,
        }
        if self.max_false_positive_rate is not None:
            payload["max_false_positive_rate"] = self.max_false_positive_rate
            payload["fpr_budget_met"] = self.fpr_budget_met
        return payload


def report_features(report: dict, candidate_name: str) -> tuple[np.ndarray, np.ndarray]:
    candidate = next(item for item in report["candidates"] if item["name"] == candidate_name)
    indices = [report["feature_names"].index(name) for name in MODEL_FEATURES]
    features = np.asarray(report["feature_values"], dtype=float)[:, indices]
    failures = ~np.asarray(candidate["per_shot"]["success"], dtype=bool)
    return features, failures


def fit_hardness_model(features: np.ndarray, failures: np.ndarray, *, l2: float = 0.01):
    """Fit standardized logistic regression with L2 regularization using SciPy only."""
    features = np.asarray(features, dtype=float)
    failures = np.asarray(failures, dtype=float)
    if failures.min() == failures.max():
        raise ValueError("training data must include both successful and failed decodes")
    mean = features.mean(axis=0)
    scale = features.std(axis=0)
    scale[scale == 0] = 1.0
    normalized = (features - mean) / scale
    design = np.column_stack([np.ones(len(features)), normalized])
    n_features = design.shape[1]

    def objective(parameters: np.ndarray) -> tuple[float, np.ndarray]:
        logits = design @ parameters
        probabilities = expit(logits)
        loss = np.mean(np.logaddexp(0, logits) - failures * logits)
        loss += 0.5 * l2 * np.dot(parameters[1:], parameters[1:])
        gradient = design.T @ (probabilities - failures) / len(features)
        gradient[1:] += l2 * parameters[1:]
        return loss, gradient

    result = minimize(
        objective,
        np.zeros(n_features),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 1000},
    )
    if not result.success:
        raise RuntimeError(f"hardness model optimization failed: {result.message}")
    return HardnessLogisticModel(mean, scale, result.x[1:], float(result.x[0]), 0.5)


def calibrate_threshold(
    model: HardnessLogisticModel,
    features: np.ndarray,
    failures: np.ndarray,
    *,
    max_false_positive_rate: float | None = None,
) -> HardnessLogisticModel:
    """Select a validation threshold by balanced accuracy or an explicit FPR cap."""
    probabilities = model.predict_proba(features)
    failures = np.asarray(failures, dtype=bool)
    if max_false_positive_rate is not None:
        if not 0.0 <= max_false_positive_rate <= 1.0:
            raise ValueError("max_false_positive_rate must be in [0, 1]")
        best = None
        best_key = None
        for threshold in np.linspace(0.05, 0.95, 19):
            predicted = probabilities >= threshold
            fpr = float(predicted[~failures].mean()) if (~failures).any() else 0.0
            if fpr > max_false_positive_rate:
                continue
            failure_recall = float(predicted[failures].mean()) if failures.any() else 0.0
            fallback_rate = float(predicted.mean())
            key = (failure_recall, -fpr, -fallback_rate, float(threshold))
            if best_key is None or key > best_key:
                best_key = key
                best = float(threshold)
        if best is None:
            return HardnessLogisticModel(
                model.mean,
                model.scale,
                model.coefficients,
                model.intercept,
                1.0,
                selection_rule="max_false_positive_rate",
                max_false_positive_rate=max_false_positive_rate,
                fpr_budget_met=False,
            )
        return HardnessLogisticModel(
            model.mean,
            model.scale,
            model.coefficients,
            model.intercept,
            best,
            selection_rule="max_false_positive_rate",
            max_false_positive_rate=max_false_positive_rate,
            fpr_budget_met=True,
        )

    best = None
    best_key = None
    for threshold in np.linspace(0.05, 0.95, 19):
        predicted = probabilities >= threshold
        failure_recall = predicted[failures].mean()
        success_recall = (~predicted[~failures]).mean()
        balanced = (failure_recall + success_recall) / 2
        fallback_rate = predicted.mean()
        key = (balanced, -fallback_rate, threshold)
        if best_key is None or key > best_key:
            best_key = key
            best = threshold
    return HardnessLogisticModel(
        model.mean,
        model.scale,
        model.coefficients,
        model.intercept,
        float(best),
        selection_rule="balanced_accuracy",
    )


def _auc(probabilities: np.ndarray, failures: np.ndarray) -> float | None:
    positives = probabilities[failures]
    negatives = probabilities[~failures]
    if not len(positives) or not len(negatives):
        return None
    ranks = rankdata(probabilities)
    return float(
        (ranks[failures].sum() - len(positives) * (len(positives) + 1) / 2)
        / (len(positives) * len(negatives))
    )


def evaluate_hardness_model(
    model: HardnessLogisticModel, features: np.ndarray, failures: np.ndarray
) -> dict[str, Any]:
    probabilities = model.predict_proba(features)
    failures = np.asarray(failures, dtype=bool)
    predicted = probabilities >= model.threshold
    targets = failures.astype(float)
    failure_recall = predicted[failures].mean() if failures.any() else None
    success_recall = (~predicted[~failures]).mean() if (~failures).any() else None
    return {
        "shots": len(failures),
        "log_loss": float(
            np.mean(
                -targets * np.log(np.clip(probabilities, 1e-15, 1))
                - (1 - targets) * np.log(np.clip(1 - probabilities, 1e-15, 1))
            )
        ),
        "brier": float(np.mean((probabilities - targets) ** 2)),
        "roc_auc": _auc(probabilities, failures),
        "balanced_accuracy": (
            (failure_recall + success_recall) / 2
            if failure_recall is not None and success_recall is not None
            else None
        ),
        "failure_recall": float(failure_recall) if failure_recall is not None else None,
        "success_recall": float(success_recall) if success_recall is not None else None,
        "false_positive_rate": (
            float(1.0 - success_recall) if success_recall is not None else None
        ),
        "fallback_rate": float(predicted.mean()),
    }


def train_hardness_model(
    train_report: dict,
    validation_report: dict,
    candidate_name: str,
    *,
    l2: float = 0.01,
    max_false_positive_rate: float | None = None,
) -> tuple[HardnessLogisticModel, dict[str, Any]]:
    train_features, train_failures = report_features(train_report, candidate_name)
    validation_features, validation_failures = report_features(validation_report, candidate_name)
    model = fit_hardness_model(train_features, train_failures, l2=l2)
    model = calibrate_threshold(
        model,
        validation_features,
        validation_failures,
        max_false_positive_rate=max_false_positive_rate,
    )
    return model, {
        "train": evaluate_hardness_model(model, train_features, train_failures),
        "validation": evaluate_hardness_model(model, validation_features, validation_failures),
    }
