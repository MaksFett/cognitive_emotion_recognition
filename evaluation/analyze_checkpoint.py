"""Evaluate a saved checkpoint and write metrics, tables, and figures.

Examples
--------
py -m evaluation.analyze_checkpoint --checkpoint baseline5
py -m evaluation.analyze_checkpoint --all
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import yaml
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer

from emotion_dataset import APPRAISAL_COLUMNS, EmotionDataset
from evaluation.figures import (
    plot_appraisal_correlations,
    plot_appraisal_distributions,
    plot_appraisal_errors,
    plot_appraisal_profiles,
    plot_appraisal_residuals,
    plot_appraisal_scatter,
    plot_calibration,
    plot_confidence,
    plot_confusion_matrices,
    plot_per_class_metrics,
    plot_roc_curves,
    plot_split_comparison,
    plot_training_curves,
)
from evaluation.statistics import (
    appraisal_statistics,
    bootstrap_confidence_intervals,
    classification_statistics,
    profile_statistics,
)
from multitask_model import MultiTaskRoberta


ROOT = Path(__file__).resolve().parent.parent


def _json_ready(value):
    if isinstance(value, dict):
        return {key: _json_ready(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_ready(item) for item in value]
    if isinstance(value, (np.floating, float)):
        number = float(value)
        if math.isnan(number) or math.isinf(number):
            return None
        return number
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, np.ndarray):
        return _json_ready(value.tolist())
    return value


def _fmt(value, digits=4):
    if value is None:
        return "—"
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return "—"
    return f"{value:.{digits}f}"


def _fmt_p(value):
    if value is None:
        return "—"
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return "—"
    if value < 0.0001:
        return "<0.0001"
    return f"{value:.4f}"


def load_root_config():
    with open(ROOT / "config.yaml", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def list_checkpoints():
    directory = ROOT / "checkpoints"
    if not directory.exists():
        return []
    found = []
    for path in sorted(directory.iterdir()):
        if path.is_dir() and (path / "best_model.pt").is_file():
            found.append(path.name)
    return found


def load_checkpoint_config(name: str) -> dict:
    directory = ROOT / "checkpoints" / name
    config_path = directory / "config.yaml"
    if config_path.exists():
        with open(config_path, encoding="utf-8") as handle:
            return yaml.safe_load(handle) or {}
    return load_root_config()


def load_model(name: str, config: dict, device: torch.device):
    weights = ROOT / "checkpoints" / name / "best_model.pt"
    if not weights.is_file():
        raise FileNotFoundError(f"Нет файла весов: {weights}")

    model = MultiTaskRoberta(
        model_name=config.get("model_name", "roberta-base"),
        num_emotions=int(config.get("num_emotions", 7)),
        num_appraisals=int(config.get("num_appraisals", 6)),
        dropout=float(config.get("dropout", 0.1)),
    )
    try:
        state = torch.load(weights, map_location=device, weights_only=True)
    except TypeError:
        state = torch.load(weights, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def collect_predictions(model, loader, device):
    emotion_true = []
    emotion_pred = []
    probabilities = []
    appraisal_true = []
    appraisal_pred = []

    with torch.no_grad():
        for batch in tqdm(loader, desc="Inference", leave=False):
            outputs = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            )
            probs = torch.softmax(outputs["emotion_logits"], dim=-1).cpu().numpy()
            preds = probs.argmax(axis=1)
            emotion_true.extend(batch["emotion_label"].numpy().tolist())
            emotion_pred.extend(preds.tolist())
            probabilities.append(probs)
            appraisal_true.append(batch["appraisal_labels"].numpy())
            appraisal_pred.append(outputs["appraisal_scores"].cpu().numpy())

    return {
        "emotion_true": np.asarray(emotion_true),
        "emotion_pred": np.asarray(emotion_pred),
        "probabilities": np.concatenate(probabilities, axis=0),
        "appraisal_true": np.concatenate(appraisal_true, axis=0),
        "appraisal_pred": np.concatenate(appraisal_pred, axis=0),
    }


def load_history(name: str) -> dict:
    log_dir = ROOT / "logs" / name
    if not log_dir.exists():
        return {}
    accumulator = EventAccumulator(str(log_dir))
    accumulator.Reload()
    history = {}
    for tag in accumulator.Tags().get("scalars", []):
        history[tag] = [
            {"step": int(event.step), "value": float(event.value)}
            for event in accumulator.Scalars(tag)
        ]
    return history


def predictions_frame(frame, outputs, class_names):
    rows = frame.copy().reset_index(drop=True)
    rows["true_emotion"] = [class_names[index] for index in outputs["emotion_true"]]
    rows["predicted_emotion"] = [class_names[index] for index in outputs["emotion_pred"]]
    rows["correct"] = outputs["emotion_true"] == outputs["emotion_pred"]
    rows["confidence"] = outputs["probabilities"].max(axis=1)
    for index, name in enumerate(class_names):
        rows[f"prob_{name}"] = outputs["probabilities"][:, index]
    for index, name in enumerate(APPRAISAL_COLUMNS):
        rows[f"pred_{name}"] = outputs["appraisal_pred"][:, index]
        rows[f"abs_err_{name}"] = np.abs(
            outputs["appraisal_true"][:, index] - outputs["appraisal_pred"][:, index]
        )
    return rows


def evaluate_split(
    split_name,
    csv_path,
    model,
    tokenizer,
    config,
    class_names,
    device,
    n_bootstrap,
):
    dataset = EmotionDataset(
        csv_path,
        tokenizer,
        int(config.get("max_length", 128)),
    )
    loader = DataLoader(
        dataset,
        batch_size=int(config.get("batch_size", 16)),
        shuffle=False,
    )
    outputs = collect_predictions(model, loader, device)
    classification = classification_statistics(
        outputs["emotion_true"],
        outputs["emotion_pred"],
        outputs["probabilities"],
        class_names,
    )
    appraisal = appraisal_statistics(
        outputs["appraisal_true"],
        outputs["appraisal_pred"],
        APPRAISAL_COLUMNS,
    )
    profiles = profile_statistics(
        outputs["emotion_true"],
        outputs["emotion_pred"],
        outputs["appraisal_true"],
        outputs["appraisal_pred"],
        class_names,
        APPRAISAL_COLUMNS,
    )
    bootstrap = bootstrap_confidence_intervals(
        outputs["emotion_true"],
        outputs["emotion_pred"],
        outputs["appraisal_true"],
        outputs["appraisal_pred"],
        n_bootstrap=n_bootstrap,
        seed=int(config.get("random_state", 42)),
    )
    source = pd.read_csv(csv_path)
    return {
        "split": split_name,
        "n_samples": int(len(source)),
        "classification": classification,
        "appraisal": appraisal,
        "profiles": profiles,
        "bootstrap": bootstrap,
        "outputs": outputs,
        "predictions": predictions_frame(source, outputs, class_names),
    }


def write_split_figures(result, class_names, figure_dir: Path):
    split = result["split"]
    outputs = result["outputs"]
    classification = result["classification"]
    appraisal = result["appraisal"]
    saved = [
        plot_confusion_matrices(
            classification["confusion_matrix"],
            class_names,
            figure_dir,
            split,
        ),
        plot_per_class_metrics(classification["per_class"], figure_dir, split),
        plot_confidence(
            outputs["emotion_true"],
            outputs["emotion_pred"],
            outputs["probabilities"],
            figure_dir,
            split,
        ),
        plot_calibration(
            classification["calibration_bins"],
            classification["ece"],
            figure_dir,
            split,
        ),
        plot_roc_curves(
            outputs["emotion_true"],
            outputs["probabilities"],
            class_names,
            figure_dir,
            split,
        ),
        plot_appraisal_errors(appraisal["per_dimension"], figure_dir, split),
        plot_appraisal_correlations(appraisal["per_dimension"], figure_dir, split),
        plot_appraisal_scatter(
            outputs["appraisal_true"],
            outputs["appraisal_pred"],
            APPRAISAL_COLUMNS,
            figure_dir,
            split,
        ),
        plot_appraisal_residuals(
            outputs["appraisal_true"],
            outputs["appraisal_pred"],
            APPRAISAL_COLUMNS,
            figure_dir,
            split,
        ),
        plot_appraisal_distributions(
            outputs["appraisal_true"],
            outputs["appraisal_pred"],
            APPRAISAL_COLUMNS,
            figure_dir,
            split,
        ),
        plot_appraisal_profiles(
            result["profiles"]["profiles"],
            APPRAISAL_COLUMNS,
            figure_dir,
            split,
        ),
    ]
    return [path.name for path in saved]


def write_tables(result, output_dir: Path):
    split = result["split"]
    pd.DataFrame(result["classification"]["per_class"]).to_csv(
        output_dir / f"classification_per_class_{split}.csv",
        index=False,
    )
    pd.DataFrame(result["appraisal"]["per_dimension"]).to_csv(
        output_dir / f"appraisal_metrics_{split}.csv",
        index=False,
    )
    pd.DataFrame(
        result["classification"]["confusion_matrix"],
        index=[row["emotion"] for row in result["classification"]["per_class"]],
        columns=[row["emotion"] for row in result["classification"]["per_class"]],
    ).to_csv(output_dir / f"confusion_matrix_{split}.csv")
    result["predictions"].to_csv(
        output_dir / f"predictions_{split}.csv",
        index=False,
    )


def build_markdown(name, config, split_results, figure_names, appraisal_trained):
    lines = [
        f"# Отчёт по чекпоинту `{name}`",
        "",
        f"- Дата: {datetime.now(timezone.utc).astimezone().isoformat(timespec='seconds')}",
        f"- Модель: {config.get('model_name', 'roberta-base')}",
        f"- Вес ошибки эмоций: {config.get('emotion_loss_weight', 1.0)}",
        f"- Вес ошибки когнитивных оценок: {config.get('appraisal_loss_weight', 1.0)}",
        f"- Окно модели: {config.get('max_length', 128)} токенов",
        "",
    ]
    if not appraisal_trained:
        lines.extend([
            "Голова когнитивных оценок у этого чекпоинта не обучалась "
            "(вес соответствующей части функции потерь равен 0). "
            "Числа MAE, корреляций и профилей сохранены, но опираться на них нельзя.",
            "",
        ])

    lines.extend([
        "## Сводные метрики",
        "",
        "| Выборка | N | Accuracy | Balanced accuracy | Macro F1 | Weighted F1 | Kappa | ROC-AUC macro | ECE | MAE | RMSE | R² | Pearson r | Spearman ρ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for split, result in split_results.items():
        clf = result["classification"]
        appr = result["appraisal"]
        lines.append(
            "| {split} | {n} | {acc} | {bacc} | {macro} | {weighted} | {kappa} | {auc} | {ece} | {mae} | {rmse} | {r2} | {pearson} | {spearman} |".format(
                split=split,
                n=result["n_samples"],
                acc=_fmt(clf["accuracy"]),
                bacc=_fmt(clf["balanced_accuracy"]),
                macro=_fmt(clf["f1_macro"]),
                weighted=_fmt(clf["f1_weighted"]),
                kappa=_fmt(clf["cohen_kappa"]),
                auc=_fmt(clf["roc_auc_macro"]),
                ece=_fmt(clf["ece"]),
                mae=_fmt(appr["mae"]),
                rmse=_fmt(appr["rmse"]),
                r2=_fmt(appr["r2"]),
                pearson=_fmt(appr["pearson_r"]),
                spearman=_fmt(appr["spearman_rho"]),
            )
        )

    for split, result in split_results.items():
        clf = result["classification"]
        appr = result["appraisal"]
        boot = result["bootstrap"]["intervals"]
        lines.extend([
            "",
            f"## Выборка `{split}`",
            "",
            f"- Средняя уверенность: {_fmt(clf['mean_confidence'])}",
            f"- Уверенность на верных ответах: {_fmt(clf['mean_confidence_correct'])}",
            f"- Уверенность на ошибках: {_fmt(clf['mean_confidence_incorrect'])}",
            f"- Log loss: {_fmt(clf['log_loss'])}",
            f"- MCC: {_fmt(clf['matthews_corrcoef'])}",
            (
                "- MAE когнитивных оценок при верной эмоции: "
                f"{_fmt(result['profiles']['appraisal_mae_when_emotion_correct'])}"
            ),
            (
                "- MAE когнитивных оценок при неверной эмоции: "
                f"{_fmt(result['profiles']['appraisal_mae_when_emotion_incorrect'])}"
            ),
            "",
            "### Бутстрэп 95% доверительные интервалы",
            "",
            "| Метрика | Среднее | Нижняя граница | Верхняя граница |",
            "|---|---:|---:|---:|",
        ])
        for metric, interval in boot.items():
            lines.append(
                f"| {metric} | {_fmt(interval['mean'])} | {_fmt(interval['low'])} | {_fmt(interval['high'])} |"
            )

        lines.extend([
            "",
            "### Классификация по эмоциям",
            "",
            "| Эмоция | Precision | Recall | F1 | Support |",
            "|---|---:|---:|---:|---:|",
        ])
        for row in clf["per_class"]:
            lines.append(
                f"| {row['emotion']} | {_fmt(row['precision'])} | {_fmt(row['recall'])} | {_fmt(row['f1'])} | {row['support']} |"
            )

        lines.extend([
            "",
            "### Когнитивные оценки",
            "",
            "| Оценка | MAE | RMSE | R² | Bias | Pearson r | p | Spearman ρ | p |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for row in appr["per_dimension"]:
            lines.append(
                "| {name} | {mae} | {rmse} | {r2} | {bias} | {pearson} | {pearson_p} | {spearman} | {spearman_p} |".format(
                    name=row["appraisal"],
                    mae=_fmt(row["mae"]),
                    rmse=_fmt(row["rmse"]),
                    r2=_fmt(row["r2"]),
                    bias=_fmt(row["bias"]),
                    pearson=_fmt(row["pearson_r"]),
                    pearson_p=_fmt_p(row["pearson_p"]),
                    spearman=_fmt(row["spearman_rho"]),
                    spearman_p=_fmt_p(row["spearman_p"]),
                )
            )

    lines.extend(["", "## Графики", ""])
    for figure in figure_names:
        lines.append(f"- `figures/{figure}`")
    lines.append("")
    return "\n".join(lines)


def analyze_checkpoint(name: str, splits: list[str], n_bootstrap: int) -> Path:
    config = load_checkpoint_config(name)
    root_config = load_root_config()
    results_root = ROOT / root_config.get("results_dir", "results")
    output_dir = results_root / name
    figure_dir = output_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Чекпоинт: {name}")
    print(f"Устройство: {device}")
    print(f"Результаты: {output_dir}")

    tokenizer = AutoTokenizer.from_pretrained(config.get("model_name", "roberta-base"))
    model = load_model(name, config, device)
    encoder = joblib.load(ROOT / "label_encoder.pkl")
    class_names = [str(item) for item in encoder.classes_]

    split_files = {
        "val": ROOT / config.get("validation_file", "data/processed/val.csv"),
        "test": ROOT / config.get("test_file", "data/processed/test.csv"),
    }

    split_results = {}
    figure_names = []
    for split in splits:
        print(f"Оценка выборки: {split}")
        result = evaluate_split(
            split,
            split_files[split],
            model,
            tokenizer,
            config,
            class_names,
            device,
            n_bootstrap,
        )
        write_tables(result, output_dir)
        figure_names.extend(write_split_figures(result, class_names, figure_dir))
        split_results[split] = result
        clf = result["classification"]
        appr = result["appraisal"]
        print(
            f"  accuracy={clf['accuracy']:.4f}  "
            f"weighted F1={clf['f1_weighted']:.4f}  "
            f"MAE={appr['mae']:.4f}  "
            f"Pearson r={appr['pearson_r']:.4f}"
        )

    if len(split_results) > 1:
        comparison = plot_split_comparison(split_results, figure_dir)
        figure_names.append(comparison.name)

    history = load_history(name)
    curves = plot_training_curves(history, figure_dir)
    if curves is not None:
        figure_names.append(curves.name)

    serializable = {
        "checkpoint": name,
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(
            timespec="seconds"
        ),
        "device": device.type,
        "config": {
            "model_name": config.get("model_name", "roberta-base"),
            "emotion_loss_weight": config.get("emotion_loss_weight", 1.0),
            "appraisal_loss_weight": config.get("appraisal_loss_weight", 1.0),
            "max_length": config.get("max_length", 128),
            "run_name": config.get("run_name", name),
        },
        "history": history,
        "splits": {
            split: {
                "n_samples": result["n_samples"],
                "classification": result["classification"],
                "appraisal": result["appraisal"],
                "profiles": result["profiles"],
                "bootstrap": result["bootstrap"],
            }
            for split, result in split_results.items()
        },
        "figures": figure_names,
    }
    with open(output_dir / "metrics.json", "w", encoding="utf-8") as handle:
        json.dump(_json_ready(serializable), handle, indent=2, ensure_ascii=False)

    appraisal_trained = float(config.get("appraisal_loss_weight", 1.0)) > 0
    report = build_markdown(
        name,
        config,
        split_results,
        figure_names,
        appraisal_trained,
    )
    (output_dir / "report.md").write_text(report, encoding="utf-8")
    print(f"Готово: {output_dir}")
    return output_dir


def parse_args():
    parser = argparse.ArgumentParser(
        description="Посчитать статистику и построить графики по чекпоинту."
    )
    parser.add_argument(
        "--checkpoint",
        help="Имя папки в checkpoints/, например baseline5.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Оценить все чекпоинты, у которых есть best_model.pt.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["val", "test"],
        choices=["val", "test"],
        help="Какие выборки оценивать. По умолчанию val и test.",
    )
    parser.add_argument(
        "--bootstrap",
        type=int,
        default=1000,
        help="Число бутстрэп-повторов для доверительных интервалов.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.all:
        names = list_checkpoints()
        if not names:
            raise SystemExit("Не найдено ни одного чекпоинта с best_model.pt.")
    elif args.checkpoint:
        names = [args.checkpoint]
    else:
        config = load_root_config()
        names = [config.get("run_name")]
        if not names[0]:
            raise SystemExit("Укажите --checkpoint или задайте run_name в config.yaml.")

    for name in names:
        analyze_checkpoint(name, args.splits, args.bootstrap)


if __name__ == "__main__":
    main()
