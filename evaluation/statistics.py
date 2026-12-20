"""Classification, appraisal, and bootstrap statistics for one split."""

from __future__ import annotations

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_fscore_support,
    r2_score,
    roc_auc_score,
)


def _safe_corr(fn, y_true, y_pred):
    if np.std(y_true) < 1e-12 or np.std(y_pred) < 1e-12:
        return float("nan"), float("nan")
    coefficient, p_value = fn(y_true, y_pred)
    return float(coefficient), float(p_value)


def expected_calibration_error(y_true, probabilities, n_bins=10):
    """Mean |accuracy - confidence| over equal-width confidence bins."""
    confidences = probabilities.max(axis=1)
    predictions = probabilities.argmax(axis=1)
    correct = (predictions == y_true).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bin_rows = []

    for index in range(n_bins):
        left, right = bins[index], bins[index + 1]
        if index == n_bins - 1:
            mask = (confidences >= left) & (confidences <= right)
        else:
            mask = (confidences >= left) & (confidences < right)
        count = int(mask.sum())
        if count == 0:
            bin_rows.append({
                "bin_left": float(left),
                "bin_right": float(right),
                "count": 0,
                "accuracy": None,
                "confidence": None,
            })
            continue
        bin_accuracy = float(correct[mask].mean())
        bin_confidence = float(confidences[mask].mean())
        ece += (count / len(y_true)) * abs(bin_accuracy - bin_confidence)
        bin_rows.append({
            "bin_left": float(left),
            "bin_right": float(right),
            "count": count,
            "accuracy": bin_accuracy,
            "confidence": bin_confidence,
        })

    return float(ece), bin_rows


def classification_statistics(y_true, y_pred, probabilities, class_names):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    probabilities = np.asarray(probabilities)
    labels = list(range(len(class_names)))

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        zero_division=0,
    )
    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    row_sums = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(
        matrix,
        row_sums,
        out=np.zeros_like(matrix, dtype=float),
        where=row_sums != 0,
    )

    ece, calibration_bins = expected_calibration_error(y_true, probabilities)
    confidences = probabilities.max(axis=1)
    correct_mask = y_pred == y_true

    try:
        roc_auc_macro = float(
            roc_auc_score(
                y_true,
                probabilities,
                multi_class="ovr",
                average="macro",
                labels=labels,
            )
        )
        roc_auc_weighted = float(
            roc_auc_score(
                y_true,
                probabilities,
                multi_class="ovr",
                average="weighted",
                labels=labels,
            )
        )
    except ValueError:
        roc_auc_macro = float("nan")
        roc_auc_weighted = float("nan")

    per_class = []
    for index, name in enumerate(class_names):
        per_class.append({
            "emotion": name,
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
        })

    return {
        "n_samples": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision_macro": float(np.mean(precision)),
        "recall_macro": float(np.mean(recall)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_weighted": float(np.average(precision, weights=support)),
        "recall_weighted": float(np.average(recall, weights=support)),
        "f1_weighted": float(
            f1_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "cohen_kappa": float(cohen_kappa_score(y_true, y_pred)),
        "matthews_corrcoef": float(matthews_corrcoef(y_true, y_pred)),
        "log_loss": float(log_loss(y_true, probabilities, labels=labels)),
        "roc_auc_macro": roc_auc_macro,
        "roc_auc_weighted": roc_auc_weighted,
        "ece": ece,
        "mean_confidence": float(confidences.mean()),
        "mean_confidence_correct": (
            float(confidences[correct_mask].mean()) if correct_mask.any() else None
        ),
        "mean_confidence_incorrect": (
            float(confidences[~correct_mask].mean()) if (~correct_mask).any() else None
        ),
        "per_class": per_class,
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
        "confusion_matrix_normalized": normalized.tolist(),
        "calibration_bins": calibration_bins,
    }


def appraisal_statistics(y_true, y_pred, appraisal_names):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    per_dimension = []
    pearson_values = []
    spearman_values = []

    for index, name in enumerate(appraisal_names):
        true_col = y_true[:, index]
        pred_col = y_pred[:, index]
        pearson_r, pearson_p = _safe_corr(pearsonr, true_col, pred_col)
        spearman_rho, spearman_p = _safe_corr(spearmanr, true_col, pred_col)
        if not np.isnan(pearson_r):
            pearson_values.append(pearson_r)
        if not np.isnan(spearman_rho):
            spearman_values.append(spearman_rho)
        per_dimension.append({
            "appraisal": name,
            "mae": float(mean_absolute_error(true_col, pred_col)),
            "rmse": float(np.sqrt(mean_squared_error(true_col, pred_col))),
            "mse": float(mean_squared_error(true_col, pred_col)),
            "r2": float(r2_score(true_col, pred_col)),
            "bias": float(np.mean(pred_col - true_col)),
            "pearson_r": pearson_r,
            "pearson_p": pearson_p,
            "spearman_rho": spearman_rho,
            "spearman_p": spearman_p,
        })

    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mse": float(mean_squared_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred, multioutput="uniform_average")),
        "pearson_r": float(np.mean(pearson_values)) if pearson_values else float("nan"),
        "spearman_rho": (
            float(np.mean(spearman_values)) if spearman_values else float("nan")
        ),
        "per_dimension": per_dimension,
    }


def profile_statistics(
    emotion_true,
    emotion_pred,
    appraisal_true,
    appraisal_pred,
    class_names,
    appraisal_names,
):
    """Mean gold and predicted appraisal profiles for each emotion."""
    emotion_true = np.asarray(emotion_true)
    emotion_pred = np.asarray(emotion_pred)
    appraisal_true = np.asarray(appraisal_true, dtype=float)
    appraisal_pred = np.asarray(appraisal_pred, dtype=float)
    rows = []

    for index, name in enumerate(class_names):
        gold_mask = emotion_true == index
        pred_mask = emotion_pred == index
        gold_profile = (
            appraisal_true[gold_mask].mean(axis=0)
            if gold_mask.any()
            else np.full(len(appraisal_names), np.nan)
        )
        pred_profile = (
            appraisal_pred[pred_mask].mean(axis=0)
            if pred_mask.any()
            else np.full(len(appraisal_names), np.nan)
        )
        if gold_mask.any() and pred_mask.any():
            profile_mae = float(np.mean(np.abs(gold_profile - pred_profile)))
        else:
            profile_mae = float("nan")
        rows.append({
            "emotion": name,
            "n_true": int(gold_mask.sum()),
            "n_pred": int(pred_mask.sum()),
            "gold_profile": {
                appraisal: float(value)
                for appraisal, value in zip(appraisal_names, gold_profile)
            },
            "predicted_profile": {
                appraisal: float(value)
                for appraisal, value in zip(appraisal_names, pred_profile)
            },
            "profile_mae": profile_mae,
        })

    emotion_correct = emotion_true == emotion_pred
    appraisal_abs_error = np.mean(np.abs(appraisal_true - appraisal_pred), axis=1)
    return {
        "profiles": rows,
        "appraisal_mae_when_emotion_correct": (
            float(appraisal_abs_error[emotion_correct].mean())
            if emotion_correct.any()
            else None
        ),
        "appraisal_mae_when_emotion_incorrect": (
            float(appraisal_abs_error[~emotion_correct].mean())
            if (~emotion_correct).any()
            else None
        ),
    }


def bootstrap_confidence_intervals(
    y_true,
    y_pred,
    appraisal_true,
    appraisal_pred,
    n_bootstrap=1000,
    seed=42,
    alpha=0.05,
):
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    appraisal_true = np.asarray(appraisal_true, dtype=float)
    appraisal_pred = np.asarray(appraisal_pred, dtype=float)
    n_samples = len(y_true)

    scores = {
        "accuracy": [],
        "f1_macro": [],
        "f1_weighted": [],
        "mae": [],
        "pearson_r": [],
    }

    for _ in range(n_bootstrap):
        indices = rng.integers(0, n_samples, size=n_samples)
        sample_true = y_true[indices]
        sample_pred = y_pred[indices]
        scores["accuracy"].append(accuracy_score(sample_true, sample_pred))
        scores["f1_macro"].append(
            f1_score(sample_true, sample_pred, average="macro", zero_division=0)
        )
        scores["f1_weighted"].append(
            f1_score(sample_true, sample_pred, average="weighted", zero_division=0)
        )
        sample_appraisal_true = appraisal_true[indices]
        sample_appraisal_pred = appraisal_pred[indices]
        scores["mae"].append(
            mean_absolute_error(sample_appraisal_true, sample_appraisal_pred)
        )
        correlations = []
        for column in range(sample_appraisal_true.shape[1]):
            coefficient, _ = _safe_corr(
                pearsonr,
                sample_appraisal_true[:, column],
                sample_appraisal_pred[:, column],
            )
            if not np.isnan(coefficient):
                correlations.append(coefficient)
        scores["pearson_r"].append(
            float(np.mean(correlations)) if correlations else float("nan")
        )

    intervals = {}
    lower_q = 100 * (alpha / 2)
    upper_q = 100 * (1 - alpha / 2)
    for name, values in scores.items():
        array = np.asarray(values, dtype=float)
        finite = array[np.isfinite(array)]
        if len(finite) == 0:
            intervals[name] = {"mean": None, "low": None, "high": None}
            continue
        intervals[name] = {
            "mean": float(finite.mean()),
            "low": float(np.percentile(finite, lower_q)),
            "high": float(np.percentile(finite, upper_q)),
        }
    return {
        "n_bootstrap": n_bootstrap,
        "alpha": alpha,
        "intervals": intervals,
    }
