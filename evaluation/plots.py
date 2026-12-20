from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    confusion_matrix,
    mean_absolute_error
)


def plot_confusion_matrix(
    y_true,
    y_pred,
    class_names,
    save_path="results/confusion_matrix.png"
):
    """
    Plot and save a confusion matrix.

    Parameters
    ----------
    y_true : array-like
        Ground-truth emotion IDs.

    y_pred : array-like
        Predicted emotion IDs.

    class_names : list[str]
        Names of emotion classes.

    save_path : str
        Output path.
    """

    save_path = Path(save_path)
    save_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    cm = confusion_matrix(
        y_true,
        y_pred
    )

    plt.figure(
        figsize=(9, 7)
    )

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        xticklabels=class_names,
        yticklabels=class_names,
        square=True
    )

    plt.xlabel(
        "Предсказанная эмоция"
    )

    plt.ylabel(
        "Истинная эмоция"
    )

    plt.title(
        "Матрица ошибок классификации эмоций"
    )

    plt.tight_layout()

    plt.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(
        f"Confusion matrix saved to: {save_path}"
    )


def calculate_appraisal_mae(
    y_true,
    y_pred,
    appraisal_names
):
    """
    Calculate MAE independently for every appraisal dimension.
    """

    if y_true.shape != y_pred.shape:
        raise ValueError(
            "y_true and y_pred must have "
            "the same shape."
        )

    if y_true.shape[1] != len(appraisal_names):
        raise ValueError(
            "Number of appraisal names does not "
            "match number of dimensions."
        )

    results = {}

    for i, name in enumerate(
        appraisal_names
    ):

        results[name] = mean_absolute_error(
            y_true[:, i],
            y_pred[:, i]
        )

    return results


def plot_appraisal_mae(
    y_true,
    y_pred,
    appraisal_names,
    save_path="results/appraisal_mae.png"
):
    """
    Plot MAE for each appraisal factor.
    """

    save_path = Path(save_path)
    save_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    mae_results = calculate_appraisal_mae(
        y_true,
        y_pred,
        appraisal_names
    )

    names = list(
        mae_results.keys()
    )

    values = list(
        mae_results.values()
    )

    plt.figure(
        figsize=(10, 6)
    )

    plt.bar(
        names,
        values
    )

    plt.xlabel(
        "Когнитивная оценка"
    )

    plt.ylabel(
        "Средняя абсолютная ошибка"
    )

    plt.title(
        "MAE по когнитивным оценкам"
    )

    plt.xticks(
        rotation=30,
        ha="right"
    )

    plt.tight_layout()

    plt.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(
        f"Appraisal MAE plot saved to: {save_path}"
    )

    return mae_results


def plot_appraisal_predictions(
    y_true,
    y_pred,
    appraisal_names,
    save_dir="results/appraisal_predictions"
):
    """
    Create one scatter plot per appraisal dimension.
    """

    save_dir = Path(save_dir)

    save_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    for i, name in enumerate(
        appraisal_names
    ):

        plt.figure(
            figsize=(7, 7)
        )

        plt.scatter(
            y_true[:, i],
            y_pred[:, i],
            alpha=0.5
        )

        min_value = min(
            y_true[:, i].min(),
            y_pred[:, i].min()
        )

        max_value = max(
            y_true[:, i].max(),
            y_pred[:, i].max()
        )

        plt.plot(
            [min_value, max_value],
            [min_value, max_value],
            linestyle="--"
        )

        plt.xlabel(
            "Истинное значение"
        )

        plt.ylabel(
            "Предсказанное значение"
        )

        plt.title(
            f"Истинные и предсказанные значения: {name}"
        )

        plt.tight_layout()

        filename = (
            name
            .replace("/", "_")
            .replace(" ", "_")
        )

        plt.savefig(
            save_dir / f"{filename}.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()