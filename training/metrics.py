import numpy as np

from sklearn.metrics import (
    f1_score,
    accuracy_score,
    mean_absolute_error
)

from scipy.stats import pearsonr


def classification_metrics(
    y_true,
    y_pred
):

    return {

        "accuracy":
            accuracy_score(
                y_true,
                y_pred
            ),

        "weighted_f1":
            f1_score(
                y_true,
                y_pred,
                average="weighted"
            ),

        "macro_f1":
            f1_score(
                y_true,
                y_pred,
                average="macro"
            )
    }


def appraisal_metrics(
    y_true,
    y_pred
):

    mae = mean_absolute_error(
        y_true,
        y_pred
    )

    correlations = []

    for i in range(
        y_true.shape[1]
    ):

        corr, _ = pearsonr(
            y_true[:, i],
            y_pred[:, i]
        )

        correlations.append(corr)

    return {

        "mae": mae,

        "pearson_r":
            np.mean(correlations)
    }