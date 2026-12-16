from pathlib import Path

import json
import pandas as pd


RESULTS_DIR = Path(
    "results"
)

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


def save_experiment_result(
    model_name,
    metrics,
    output_file=RESULTS_DIR / "benchmark_results.json"
):
    """
    Save one experiment result.

    Example
    -------
    save_experiment_result(
        "multitask_roberta",
        {
            "accuracy": 0.82,
            "weighted_f1": 0.81,
            "macro_f1": 0.79,
            "mae": 0.12,
            "pearson_r": 0.68
        }
    )
    """

    output_file = Path(
        output_file
    )

    if output_file.exists():

        with open(
            output_file,
            "r",
            encoding="utf-8"
        ) as f:

            results = json.load(f)

    else:

        results = {}

    results[model_name] = metrics

    with open(
        output_file,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            results,
            f,
            indent=4
        )

    print(
        f"Experiment saved: {model_name}"
    )


def load_benchmark_results(
    input_file=RESULTS_DIR / "benchmark_results.json"
):
    """
    Load benchmark results into a pandas DataFrame.
    """

    input_file = Path(
        input_file
    )

    if not input_file.exists():

        raise FileNotFoundError(
            f"Results file not found: {input_file}"
        )

    with open(
        input_file,
        "r",
        encoding="utf-8"
    ) as f:

        results = json.load(f)

    rows = []

    for model_name, metrics in results.items():

        row = {
            "model": model_name
        }

        row.update(metrics)

        rows.append(row)

    return pd.DataFrame(
        rows
    )


def print_benchmark_table(
    input_file=RESULTS_DIR / "benchmark_results.json"
):
    """
    Print a compact comparison table.
    """

    df = load_benchmark_results(
        input_file
    )

    columns = [
        "model",
        "accuracy",
        "weighted_f1",
        "macro_f1",
        "mae",
        "pearson_r"
    ]

    existing_columns = [
        c for c in columns
        if c in df.columns
    ]

    print(
        "\nBenchmark results:"
    )

    print(
        df[existing_columns].to_string(
            index=False
        )
    )


if __name__ == "__main__":

    print_benchmark_table()