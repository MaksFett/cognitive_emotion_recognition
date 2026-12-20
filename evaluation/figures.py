"""Dissertation figures for one evaluated checkpoint split."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import roc_curve
from sklearn.preprocessing import label_binarize


plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "font.size": 11,
    "font.family": "DejaVu Sans",
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.unicode_minus": False,
})

SPLIT_LABELS = {
    "val": "валидация",
    "test": "тест",
}


def _split_label(split: str) -> str:
    return SPLIT_LABELS.get(split, split)


def _save(fig, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def _safe_name(name: str) -> str:
    return name.replace("/", "_").replace(" ", "_")


def plot_confusion_matrices(matrix, class_names, save_dir: Path, split: str):
    matrix = np.asarray(matrix)
    row_sums = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(
        matrix,
        row_sums,
        out=np.zeros_like(matrix, dtype=float),
        where=row_sums != 0,
    )

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        square=True,
        ax=axes[0],
        cbar=False,
    )
    axes[0].set_title(f"Матрица ошибок ({_split_label(split)})")
    axes[0].set_xlabel("Предсказанная эмоция")
    axes[0].set_ylabel("Истинная эмоция")

    sns.heatmap(
        normalized,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        square=True,
        vmin=0,
        vmax=1,
        ax=axes[1],
        cbar=False,
    )
    axes[1].set_title(f"Нормировка по истинному классу ({_split_label(split)})")
    axes[1].set_xlabel("Предсказанная эмоция")
    axes[1].set_ylabel("Истинная эмоция")
    return _save(fig, save_dir / f"confusion_matrix_{split}.png")


def plot_per_class_metrics(per_class, save_dir: Path, split: str):
    names = [row["emotion"] for row in per_class]
    x = np.arange(len(names))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.bar(x - width, [row["precision"] for row in per_class], width, label="Точность")
    ax.bar(x, [row["recall"] for row in per_class], width, label="Полнота")
    ax.bar(x + width, [row["f1"] for row in per_class], width, label="F1")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Значение")
    ax.set_title(f"Метрики классификации по классам ({_split_label(split)})")
    ax.legend(frameon=False)
    return _save(fig, save_dir / f"per_class_metrics_{split}.png")


def plot_confidence(y_true, y_pred, probabilities, save_dir: Path, split: str):
    confidences = np.asarray(probabilities).max(axis=1)
    correct = np.asarray(y_pred) == np.asarray(y_true)

    fig, ax = plt.subplots(figsize=(8, 5))
    bins = np.linspace(0, 1, 16)
    if correct.any():
        ax.hist(
            confidences[correct],
            bins=bins,
            alpha=0.75,
            label="Верно",
            color="#3d6f9a",
        )
    if (~correct).any():
        ax.hist(
            confidences[~correct],
            bins=bins,
            alpha=0.75,
            label="Ошибка",
            color="#d4534a",
        )
    ax.set_xlabel("Предсказанная уверенность")
    ax.set_ylabel("Количество")
    ax.set_title(f"Уверенность верных и ошибочных предсказаний ({_split_label(split)})")
    ax.legend(frameon=False)
    return _save(fig, save_dir / f"confidence_{split}.png")


def plot_calibration(calibration_bins, ece, save_dir: Path, split: str):
    centers = []
    accuracies = []
    confidences = []
    counts = []
    for row in calibration_bins:
        if not row["count"]:
            continue
        centers.append((row["bin_left"] + row["bin_right"]) / 2)
        accuracies.append(row["accuracy"])
        confidences.append(row["confidence"])
        counts.append(row["count"])

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot([0, 1], [0, 1], linestyle="--", color="#8a8178", label="Идеальная калибровка")
    if centers:
        axes[0].plot(confidences, accuracies, marker="o", color="#3d6f9a", label="Модель")
    axes[0].set_xlim(0, 1)
    axes[0].set_ylim(0, 1)
    axes[0].set_xlabel("Средняя уверенность")
    axes[0].set_ylabel("Доля верных ответов")
    axes[0].set_title(f"Диаграмма надёжности ({_split_label(split)}), ECE = {ece:.3f}")
    axes[0].legend(frameon=False)

    axes[1].bar(
        [(row["bin_left"] + row["bin_right"]) / 2 for row in calibration_bins],
        [row["count"] for row in calibration_bins],
        width=0.08,
        color="#6d5aa8",
    )
    axes[1].set_xlabel("Уверенность")
    axes[1].set_ylabel("Количество")
    axes[1].set_title(f"Гистограмма уверенности ({_split_label(split)})")
    return _save(fig, save_dir / f"calibration_{split}.png")


def plot_roc_curves(y_true, probabilities, class_names, save_dir: Path, split: str):
    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities)
    labels = list(range(len(class_names)))
    binary = label_binarize(y_true, classes=labels)

    fig, ax = plt.subplots(figsize=(8, 6.5))
    for index, name in enumerate(class_names):
        if binary[:, index].sum() == 0 or binary[:, index].sum() == len(binary):
            continue
        fpr, tpr, _ = roc_curve(binary[:, index], probabilities[:, index])
        ax.plot(fpr, tpr, label=name)
    ax.plot([0, 1], [0, 1], linestyle="--", color="#8a8178")
    ax.set_xlabel("Доля ложноположительных")
    ax.set_ylabel("Доля истинноположительных")
    ax.set_title(f"ROC-кривые «один против остальных» ({_split_label(split)})")
    ax.legend(frameon=False, loc="lower right")
    return _save(fig, save_dir / f"roc_{split}.png")


def plot_appraisal_errors(per_dimension, save_dir: Path, split: str):
    names = [row["appraisal"] for row in per_dimension]
    x = np.arange(len(names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.bar(x - width / 2, [row["mae"] for row in per_dimension], width, label="MAE")
    ax.bar(x + width / 2, [row["rmse"] for row in per_dimension], width, label="RMSE")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=25, ha="right")
    ax.set_ylabel("Ошибка")
    ax.set_title(f"Ошибка по когнитивным оценкам ({_split_label(split)})")
    ax.legend(frameon=False)
    return _save(fig, save_dir / f"appraisal_errors_{split}.png")


def plot_appraisal_correlations(per_dimension, save_dir: Path, split: str):
    names = [row["appraisal"] for row in per_dimension]
    x = np.arange(len(names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.bar(
        x - width / 2,
        [row["pearson_r"] for row in per_dimension],
        width,
        label="Пирсон r",
    )
    ax.bar(
        x + width / 2,
        [row["spearman_rho"] for row in per_dimension],
        width,
        label="Спирмен ρ",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=25, ha="right")
    ax.set_ylim(-0.05, 1.05)
    ax.set_ylabel("Корреляция")
    ax.set_title(f"Корреляция по когнитивным оценкам ({_split_label(split)})")
    ax.legend(frameon=False)
    ax.axhline(0, color="#8a8178", linewidth=0.8)
    return _save(fig, save_dir / f"appraisal_correlations_{split}.png")


def plot_appraisal_scatter(y_true, y_pred, appraisal_names, save_dir: Path, split: str):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    fig, axes = plt.subplots(2, 3, figsize=(13, 8.5))
    for index, name in enumerate(appraisal_names):
        ax = axes[index // 3, index % 3]
        ax.scatter(y_true[:, index], y_pred[:, index], alpha=0.55, s=28, color="#3d6f9a")
        low = min(y_true[:, index].min(), y_pred[:, index].min())
        high = max(y_true[:, index].max(), y_pred[:, index].max())
        ax.plot([low, high], [low, high], linestyle="--", color="#8a8178")
        ax.set_title(name)
        ax.set_xlabel("Истинное значение")
        ax.set_ylabel("Предсказанное значение")
        ax.set_xlim(-0.05, 1.05)
        ax.set_ylim(-0.05, 1.05)
    fig.suptitle(f"Истинные и предсказанные оценки ({_split_label(split)})", y=1.02)
    return _save(fig, save_dir / f"appraisal_scatter_{split}.png")


def plot_appraisal_residuals(y_true, y_pred, appraisal_names, save_dir: Path, split: str):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    residuals = y_pred - y_true
    fig, axes = plt.subplots(2, 3, figsize=(13, 8.5))
    for index, name in enumerate(appraisal_names):
        ax = axes[index // 3, index % 3]
        ax.scatter(y_pred[:, index], residuals[:, index], alpha=0.55, s=28, color="#c47a3a")
        ax.axhline(0, linestyle="--", color="#8a8178")
        ax.set_title(name)
        ax.set_xlabel("Предсказанное значение")
        ax.set_ylabel("Остаток")
    fig.suptitle(f"Остатки когнитивных оценок ({_split_label(split)})", y=1.02)
    return _save(fig, save_dir / f"appraisal_residuals_{split}.png")


def plot_appraisal_distributions(y_true, y_pred, appraisal_names, save_dir: Path, split: str):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    fig, axes = plt.subplots(2, 3, figsize=(13, 8.5))
    for index, name in enumerate(appraisal_names):
        ax = axes[index // 3, index % 3]
        sns.kdeplot(y_true[:, index], ax=ax, label="Истинные", color="#3d6f9a", fill=True, alpha=0.25)
        sns.kdeplot(y_pred[:, index], ax=ax, label="Предсказанные", color="#d4534a", fill=True, alpha=0.25)
        ax.set_title(name)
        ax.set_xlabel("Значение")
        ax.set_ylabel("Плотность")
        ax.set_xlim(-0.05, 1.05)
        if index == 0:
            ax.legend(frameon=False)
        else:
            legend = ax.get_legend()
            if legend is not None:
                legend.remove()
    fig.suptitle(f"Распределения когнитивных оценок ({_split_label(split)})", y=1.02)
    return _save(fig, save_dir / f"appraisal_distributions_{split}.png")


def plot_appraisal_profiles(profile_rows, appraisal_names, save_dir: Path, split: str):
    emotions = [row["emotion"] for row in profile_rows]
    gold = np.array([
        [row["gold_profile"][name] for name in appraisal_names]
        for row in profile_rows
    ])
    predicted = np.array([
        [row["predicted_profile"][name] for name in appraisal_names]
        for row in profile_rows
    ])

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))
    sns.heatmap(
        gold,
        annot=True,
        fmt=".2f",
        cmap="YlGnBu",
        xticklabels=appraisal_names,
        yticklabels=emotions,
        vmin=0,
        vmax=1,
        ax=axes[0],
    )
    axes[0].set_title(f"Эталонные профили оценок ({_split_label(split)})")
    axes[0].tick_params(axis="x", rotation=30)
    for label in axes[0].get_xticklabels():
        label.set_ha("right")

    sns.heatmap(
        predicted,
        annot=True,
        fmt=".2f",
        cmap="YlOrRd",
        xticklabels=appraisal_names,
        yticklabels=emotions,
        vmin=0,
        vmax=1,
        ax=axes[1],
    )
    axes[1].set_title(f"Предсказанные профили оценок ({_split_label(split)})")
    axes[1].tick_params(axis="x", rotation=30)
    for label in axes[1].get_xticklabels():
        label.set_ha("right")
    return _save(fig, save_dir / f"appraisal_profiles_{split}.png")


def plot_split_comparison(split_metrics, save_dir: Path):
    labels = ["Доля верных", "Макро F1", "Взвешенная F1", "MAE", "Пирсон r"]
    keys = ["accuracy", "f1_macro", "f1_weighted", "mae", "pearson_r"]
    splits = list(split_metrics)
    x = np.arange(len(labels))
    width = 0.35 if len(splits) == 2 else 0.5

    fig, ax = plt.subplots(figsize=(10, 5.5))
    for offset, split in enumerate(splits):
        values = []
        for key in keys:
            if key in split_metrics[split]["classification"]:
                values.append(split_metrics[split]["classification"][key])
            else:
                values.append(split_metrics[split]["appraisal"][key])
        shift = (offset - (len(splits) - 1) / 2) * width
        ax.bar(x + shift, values, width, label=_split_label(split))
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Значение")
    ax.set_title("Основные метрики на валидации и тесте")
    ax.legend(frameon=False)
    return _save(fig, save_dir / "split_comparison.png")


def plot_training_curves(history, save_dir: Path):
    if not history:
        return None

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))

    train = history.get("train/loss", [])
    if train:
        steps = [item["step"] for item in train]
        values = np.array([item["value"] for item in train], dtype=float)
        axes[0].plot(steps, values, color="#c5d4e0", linewidth=1, label="Потери на батче")
        window = max(5, len(values) // 20)
        if len(values) >= window:
            kernel = np.ones(window) / window
            smooth = np.convolve(values, kernel, mode="valid")
            axes[0].plot(
                steps[window - 1 :],
                smooth,
                color="#3d6f9a",
                linewidth=2,
                label=f"Скользящее среднее ({window})",
            )
        axes[0].legend(frameon=False)
    axes[0].set_title("Потери при обучении")
    axes[0].set_xlabel("Шаг")
    axes[0].set_ylabel("Потери")

    val_f1 = history.get("val/weighted_f1", [])
    if val_f1:
        axes[1].plot(
            [item["step"] + 1 for item in val_f1],
            [item["value"] for item in val_f1],
            marker="o",
            color="#3d6f9a",
        )
    axes[1].set_title("Взвешенная F1 на валидации")
    axes[1].set_xlabel("Эпоха")
    axes[1].set_ylabel("Взвешенная F1")
    axes[1].set_ylim(0, 1.05)

    val_mae = history.get("val/mae", [])
    if val_mae:
        axes[2].plot(
            [item["step"] + 1 for item in val_mae],
            [item["value"] for item in val_mae],
            marker="o",
            color="#c47a3a",
        )
    axes[2].set_title("MAE на валидации")
    axes[2].set_xlabel("Эпоха")
    axes[2].set_ylabel("MAE")

    return _save(fig, save_dir / "training_curves.png")
