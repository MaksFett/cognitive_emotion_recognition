"""Score text with a saved multitask checkpoint."""

from __future__ import annotations

import threading
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import joblib
import torch
import yaml
from transformers import AutoTokenizer

from evaluation.explainability import ExplanationConfig
from multitask_model import MultiTaskRoberta

from .report import build_markdown


PROJECT_ROOT = Path(__file__).resolve().parent.parent

EMOTION_META = {
    "Anger": ("Гнев", "#d4534a"),
    "Disgust": ("Отвращение", "#6f8f32"),
    "Fear": ("Страх", "#6d5aa8"),
    "Guilt": ("Вина", "#c47a3a"),
    "Joy": ("Радость", "#c8960a"),
    "Sadness": ("Грусть", "#3d6f9a"),
    "Shame": ("Стыд", "#a85a78"),
}

APPRAISAL_META = {
    "Attention": "Внимание",
    "Certainty": "Определённость",
    "Effort": "Усилие",
    "Pleasantness": "Приятность",
    "Responsibility/Control": "Ответственность/контроль",
    "Situational Control": "Контроль ситуации",
}

APPRAISAL_DESCRIPTIONS = {
    "Attention": {
        "high": "Событие сильно приковывает внимание.",
        "low": "Событие почти не привлекает внимание.",
    },
    "Certainty": {
        "high": "Ситуация воспринимается как определённая.",
        "low": "Ситуация воспринимается как неопределённая.",
    },
    "Effort": {
        "high": "Ситуация требует большого усилия.",
        "low": "Ситуация почти не требует усилия.",
    },
    "Pleasantness": {
        "high": "Ситуация воспринимается как приятная.",
        "low": "Ситуация воспринимается как неприятная.",
    },
    "Responsibility/Control": {
        "high": "Ответственность или контроль приписываются сильно.",
        "low": "Ответственность или контроль почти не приписываются.",
    },
    "Situational Control": {
        "high": "Ситуация воспринимается как хорошо управляемая.",
        "low": "Ситуация воспринимается как почти неуправляемая.",
    },
}

LEVEL_RU = {
    "high": "высокий",
    "moderate": "умеренный",
    "low": "низкий",
}

_SENTENCE_ENDS = set(".!?…")
_MAX_CHARS = 15_000
_MAX_SENTENCES = 80


class AnalysisError(ValueError):
    """The request is valid HTTP, but the text or options cannot be scored."""


def split_sentences(text: str) -> list[tuple[int, int]]:
    """Return character spans of sentences, including their end punctuation."""
    spans = []
    length = len(text)
    index = 0

    while index < length:
        while index < length and text[index].isspace():
            index += 1
        if index >= length:
            break

        start = index
        while (
            index < length
            and text[index] not in _SENTENCE_ENDS
            and text[index] != "\n"
        ):
            index += 1
        if index < length and text[index] in _SENTENCE_ENDS:
            while index < length and text[index] in _SENTENCE_ENDS:
                index += 1

        if text[start:index].strip():
            spans.append((start, index))

        if index < length and text[index] == "\n":
            index += 1

    return spans


def _level(value: float, config: ExplanationConfig) -> str:
    if value >= config.high_threshold:
        return "high"
    if value <= config.low_threshold:
        return "low"
    return "moderate"


def _rule_lines(emotion: str, scores: dict, config: ExplanationConfig) -> list[str]:
    name = emotion.lower()
    lines = []

    if (
        name == "anger"
        and scores["Responsibility/Control"] >= config.high_threshold
        and scores["Certainty"] >= config.high_threshold
    ):
        lines.append(
            "Такой профиль согласуется с гневом: высокая ответственность "
            "или контроль и высокая определённость."
        )
    elif (
        name == "fear"
        and scores["Situational Control"] <= config.low_threshold
    ):
        lines.append(
            "Такой профиль согласуется со страхом: "
            "низкий контроль над ситуацией."
        )
    elif (
        name == "joy"
        and scores["Pleasantness"] >= config.high_threshold
    ):
        lines.append(
            "Такой профиль согласуется с радостью: высокая приятность."
        )
    elif (
        name == "sadness"
        and scores["Pleasantness"] <= config.low_threshold
    ):
        lines.append(
            "Такой профиль согласуется с грустью: низкая приятность."
        )
    elif (
        name == "guilt"
        and scores["Responsibility/Control"] >= config.high_threshold
    ):
        lines.append(
            "Такой профиль согласуется с виной: "
            "высокая ответственность или контроль."
        )
    elif (
        name == "shame"
        and scores["Responsibility/Control"] >= config.high_threshold
    ):
        lines.append(
            "Такой профиль согласуется со стыдом: "
            "высокая ответственность или контроль."
        )
    elif (
        name == "disgust"
        and scores["Pleasantness"] <= config.low_threshold
    ):
        lines.append(
            "Такой профиль согласуется с отвращением: низкая приятность."
        )

    return lines


def _explain(
    emotion: str,
    appraisals: list[dict],
    config: ExplanationConfig,
    top_k: int,
) -> tuple[list[dict], list[str]]:
    scores = {item["name"]: item["value"] for item in appraisals}
    interpretation = []

    for item in appraisals:
        if item["level"] not in ("high", "low"):
            continue
        interpretation.append(
            APPRAISAL_DESCRIPTIONS[item["name"]][item["level"]]
        )

    interpretation.extend(_rule_lines(emotion, scores, config))

    ranked = sorted(
        appraisals,
        key=lambda item: item["value"],
        reverse=True,
    )
    dominant = [
        {"name": item["name"], "ru": item["ru"], "value": item["value"]}
        for item in ranked[:top_k]
    ]
    return dominant, interpretation


class ModelService:
    def __init__(self, root: Path = PROJECT_ROOT):
        self.root = root
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self._lock = threading.Lock()
        self._model = None
        self._tokenizer = None
        self._tokenizer_name = None
        self._checkpoint = None
        self._max_length = 128
        self._appraisal_trained = True
        encoder = joblib.load(root / "label_encoder.pkl")
        self.emotion_names = [str(name) for name in encoder.classes_]

    def meta(self) -> dict:
        return {
            "device": self.device.type,
            "emotions": [
                {
                    "name": name,
                    "ru": EMOTION_META.get(name, (name, "#8a8178"))[0],
                    "color": EMOTION_META.get(name, (name, "#8a8178"))[1],
                }
                for name in self.emotion_names
            ],
            "appraisals": [
                {"name": name, "ru": label}
                for name, label in APPRAISAL_META.items()
            ],
            "checkpoints": self.checkpoints(),
            "max_chars": _MAX_CHARS,
            "max_sentences": _MAX_SENTENCES,
        }

    def checkpoints(self) -> list[dict]:
        directory = self.root / "checkpoints"
        if not directory.exists():
            return []

        found = []
        for path in sorted(directory.iterdir()):
            if not path.is_dir():
                continue
            config_path = path / "config.yaml"
            config = {}
            if config_path.exists():
                with open(config_path, encoding="utf-8") as handle:
                    config = yaml.safe_load(handle) or {}
            found.append({
                "name": path.name,
                "available": (path / "best_model.pt").is_file(),
                "model_name": config.get("model_name", "roberta-base"),
                "max_length": int(config.get("max_length", 128)),
                "appraisal_loss_weight": float(
                    config.get("appraisal_loss_weight", 1.0)
                ),
            })
        return found

    def _checkpoint_config(self, name: str) -> dict:
        if not name or any(part in name for part in ("/", "\\", "..")):
            raise AnalysisError("Неизвестное имя чекпоинта.")

        directory = self.root / "checkpoints" / name
        weights = directory / "best_model.pt"
        if not weights.is_file():
            raise AnalysisError(
                f"Нет файла весов: checkpoints/{name}/best_model.pt. "
                "Обучите модель или положите туда сохранённый state dict."
            )

        config_path = directory / "config.yaml"
        if config_path.exists():
            with open(config_path, encoding="utf-8") as handle:
                config = yaml.safe_load(handle) or {}
        else:
            with open(self.root / "config.yaml", encoding="utf-8") as handle:
                config = yaml.safe_load(handle)
        return config

    def _ensure_model(self, name: str) -> None:
        if self._checkpoint == name and self._model is not None:
            return

        config = self._checkpoint_config(name)
        model_name = config.get("model_name", "roberta-base")
        if self._tokenizer is None or self._tokenizer_name != model_name:
            self._tokenizer = AutoTokenizer.from_pretrained(model_name)
            self._tokenizer_name = model_name

        model = MultiTaskRoberta(
            model_name=model_name,
            num_emotions=int(config.get("num_emotions", 7)),
            num_appraisals=int(config.get("num_appraisals", 6)),
            dropout=float(config.get("dropout", 0.1)),
        )
        try:
            state = torch.load(
                self.root / "checkpoints" / name / "best_model.pt",
                map_location=self.device,
                weights_only=True,
            )
        except TypeError:
            state = torch.load(
                self.root / "checkpoints" / name / "best_model.pt",
                map_location=self.device,
            )
        model.load_state_dict(state)
        model.to(self.device)
        model.eval()

        self._model = model
        self._checkpoint = name
        self._max_length = int(config.get("max_length", 128))
        self._appraisal_trained = (
            float(config.get("appraisal_loss_weight", 1.0)) > 0
        )

    def _score_batch(self, texts: list[str]) -> list[dict]:
        tokenizer = self._tokenizer
        encoded = tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=self._max_length,
            return_tensors="pt",
        )
        token_counts = [
            len(tokenizer.encode(text, add_special_tokens=True))
            for text in texts
        ]
        encoded = {
            key: value.to(self.device)
            for key, value in encoded.items()
        }

        with torch.no_grad():
            outputs = self._model(
                input_ids=encoded["input_ids"],
                attention_mask=encoded["attention_mask"],
            )

        probabilities = torch.softmax(
            outputs["emotion_logits"],
            dim=-1,
        ).cpu()
        appraisals = outputs["appraisal_scores"].cpu()

        rows = []
        for index, text in enumerate(texts):
            probs = probabilities[index].tolist()
            scores = appraisals[index].tolist()
            winner = max(range(len(probs)), key=probs.__getitem__)
            rows.append({
                "text": text,
                "n_tokens": token_counts[index],
                "truncated": token_counts[index] > self._max_length,
                "emotion_index": winner,
                "probabilities": probs,
                "appraisal_scores": scores,
            })
        return rows

    def _present(
        self,
        raw: dict,
        start: int,
        end: int,
        index: int,
        config: ExplanationConfig,
        top_k: int,
        uncertainty_threshold: float,
    ) -> dict:
        emotion = self.emotion_names[raw["emotion_index"]]
        label, color = EMOTION_META.get(emotion, (emotion, "#8a8178"))
        confidence = float(raw["probabilities"][raw["emotion_index"]])

        probabilities = []
        for name, value in zip(self.emotion_names, raw["probabilities"]):
            ru, emotion_color = EMOTION_META.get(name, (name, "#8a8178"))
            probabilities.append({
                "name": name,
                "ru": ru,
                "color": emotion_color,
                "value": float(value),
            })

        appraisal_rows = []
        for name, value in zip(APPRAISAL_META, raw["appraisal_scores"]):
            level = _level(float(value), config)
            appraisal_rows.append({
                "name": name,
                "ru": APPRAISAL_META[name],
                "value": float(value),
                "level": level,
                "level_ru": LEVEL_RU[level],
            })

        dominant, interpretation = _explain(
            emotion,
            appraisal_rows,
            config,
            top_k,
        )

        return {
            "index": index,
            "text": raw["text"],
            "start": start,
            "end": end,
            "n_tokens": raw["n_tokens"],
            "truncated": raw["truncated"],
            "max_length": self._max_length,
            "emotion": emotion,
            "emotion_ru": label,
            "color": color,
            "confidence": confidence,
            "uncertain": confidence < uncertainty_threshold,
            "probabilities": probabilities,
            "appraisals": appraisal_rows,
            "dominant_appraisals": dominant,
            "interpretation": interpretation,
        }

    def _summary(self, segments: list[dict]) -> dict:
        grouped_confidence = defaultdict(list)
        for segment in segments:
            grouped_confidence[segment["emotion"]].append(
                segment["confidence"]
            )

        emotions = []
        for name in self.emotion_names:
            ru, color = EMOTION_META.get(name, (name, "#8a8178"))
            values = grouped_confidence.get(name, [])
            emotions.append({
                "name": name,
                "ru": ru,
                "color": color,
                "count": len(values),
                "share": len(values) / len(segments),
                "mean_confidence": (
                    sum(values) / len(values) if values else 0.0
                ),
            })

        dominant = max(
            emotions,
            key=lambda item: (item["count"], item["mean_confidence"]),
        )
        width = len(segments)
        mean_appraisals = []
        for position, name in enumerate(APPRAISAL_META):
            total = sum(
                segment["appraisals"][position]["value"]
                for segment in segments
            )
            mean_appraisals.append({
                "name": name,
                "ru": APPRAISAL_META[name],
                "value": total / width,
            })

        return {
            "n_sentences": width,
            "n_uncertain": sum(
                1 for segment in segments if segment["uncertain"]
            ),
            "dominant_emotion": dominant["name"],
            "dominant_emotion_ru": dominant["ru"],
            "dominant_color": dominant["color"],
            "dominant_count": dominant["count"],
            "emotions": emotions,
            "mean_appraisals": mean_appraisals,
        }

    def analyze(self, body: dict) -> dict:
        text = body.get("text")
        if not isinstance(text, str) or not text.strip():
            raise AnalysisError("Введите текст.")
        if len(text) > _MAX_CHARS:
            raise AnalysisError(
                f"Текст длиннее {_MAX_CHARS} символов. Сократите его."
            )

        mode = body.get("mode", "sentences")
        if mode not in ("sentences", "document"):
            raise AnalysisError("Неизвестный режим анализа.")

        try:
            uncertainty = float(body.get("uncertainty_threshold", 0.45))
            high = float(body.get("high_threshold", 0.70))
            low = float(body.get("low_threshold", 0.30))
            top_k = int(body.get("top_k", 3))
        except (TypeError, ValueError) as error:
            raise AnalysisError("Пороги заданы нечислом.") from error

        if not 0.0 <= uncertainty <= 1.0:
            raise AnalysisError("Порог уверенности должен быть от 0 до 1.")
        if not 0.0 < low < high < 1.0:
            raise AnalysisError(
                "Нижний порог оценки должен быть меньше верхнего, "
                "оба — между 0 и 1."
            )
        if not 1 <= top_k <= len(APPRAISAL_META):
            raise AnalysisError("Число ведущих оценок должно быть от 1 до 6.")

        checkpoint = str(body.get("checkpoint") or "").strip()
        include_document = bool(body.get("include_document")) and (
            mode == "sentences"
        )
        config = ExplanationConfig(
            high_threshold=high,
            low_threshold=low,
        )

        with self._lock:
            self._ensure_model(checkpoint)

            if mode == "document":
                pieces = [(text, 0, len(text))]
            else:
                spans = split_sentences(text)
                if not spans:
                    raise AnalysisError("В тексте нет предложений.")
                if len(spans) > _MAX_SENTENCES:
                    raise AnalysisError(
                        f"Слишком много предложений ({len(spans)}). "
                        f"Максимум — {_MAX_SENTENCES}."
                    )
                pieces = [
                    (text[start:end], start, end)
                    for start, end in spans
                ]

            raw_rows = self._score_batch(
                [piece[0] for piece in pieces]
            )
            segments = [
                self._present(
                    raw,
                    start,
                    end,
                    index,
                    config,
                    top_k,
                    uncertainty,
                )
                for index, (raw, (_, start, end)) in enumerate(
                    zip(raw_rows, pieces)
                )
            ]

            document = None
            if include_document:
                raw_document = self._score_batch([text])[0]
                document = self._present(
                    raw_document,
                    0,
                    len(text),
                    -1,
                    config,
                    top_k,
                    uncertainty,
                )

        payload = {
            "mode": mode,
            "checkpoint": checkpoint,
            "device": self.device.type,
            "max_length": self._max_length,
            "appraisal_trained": self._appraisal_trained,
            "uncertainty_threshold": uncertainty,
            "high_threshold": high,
            "low_threshold": low,
            "top_k": top_k,
            "text": text,
            "summary": (
                self._summary(segments) if mode == "sentences" else None
            ),
            "document": document,
            "segments": segments,
            "generated_at": datetime.now(timezone.utc).astimezone().isoformat(
                timespec="seconds"
            ),
        }
        payload["report_markdown"] = build_markdown(payload)
        return payload
