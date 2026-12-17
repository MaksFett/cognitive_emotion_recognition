"""Plain-text report of one analysis, for download."""

from __future__ import annotations


def _percent(value: float) -> str:
    return f"{value:.1%}"


def _score(value: float) -> str:
    return f"{value:.3f}"


def _segment_lines(segment: dict, heading: str) -> list[str]:
    lines = [
        f"## {heading}",
        "",
        segment["text"],
        "",
        (
            f"Эмоция: {segment['emotion_ru']} "
            f"({segment['emotion']}, {_percent(segment['confidence'])})"
        ),
    ]

    if segment["uncertain"]:
        lines.append("Уверенность ниже заданного порога.")

    if segment["truncated"]:
        lines.append(
            "Фрагмент длиннее окна модели: "
            f"учтены первые {segment['max_length']} токенов "
            f"из {segment['n_tokens']}."
        )

    lines.extend(["", "Вероятности эмоций:"])
    for item in segment["probabilities"]:
        lines.append(
            f"- {item['ru']} ({item['name']}): {_percent(item['value'])}"
        )

    lines.extend(["", "Когнитивные оценки:"])
    for item in segment["appraisals"]:
        lines.append(
            f"- {item['ru']} ({item['name']}): "
            f"{_score(item['value'])} ({item['level_ru']})"
        )

    lines.extend(["", "Наиболее сильные оценки:"])
    for item in segment["dominant_appraisals"]:
        lines.append(f"- {item['ru']}: {_score(item['value'])}")

    lines.extend(["", "Интерпретация:"])
    if segment["interpretation"]:
        for line in segment["interpretation"]:
            lines.append(f"- {line}")
    else:
        lines.append("- Нет выраженных оценок за выбранными порогами.")

    lines.append("")
    return lines


def build_markdown(payload: dict) -> str:
    mode = (
        "по предложениям"
        if payload["mode"] == "sentences"
        else "весь текст"
    )
    lines = [
        "# Разбор текста",
        "",
        f"- Дата: {payload['generated_at']}",
        f"- Чекпоинт: {payload['checkpoint']}",
        f"- Устройство: {payload['device']}",
        f"- Режим: {mode}",
        f"- Окно модели: {payload['max_length']} токенов",
        (
            "- Порог неуверенного предсказания: "
            f"{payload['uncertainty_threshold']:.2f}"
        ),
        (
            "- Пороги когнитивных оценок: "
            f"низкая ≤ {payload['low_threshold']:.2f}, "
            f"высокая ≥ {payload['high_threshold']:.2f}"
        ),
        "",
        "## Текст",
        "",
        payload["text"],
        "",
    ]

    summary = payload.get("summary")
    if summary:
        lines.extend([
            "## Сводка по предложениям",
            "",
            f"Предложений: {summary['n_sentences']}.",
            f"Ниже порога уверенности: {summary['n_uncertain']}.",
            (
                "Чаще всего: "
                f"{summary['dominant_emotion_ru']} "
                f"({summary['dominant_count']} из {summary['n_sentences']})."
            ),
            "",
            "Распределение эмоций:",
        ])
        for item in summary["emotions"]:
            if item["count"] == 0:
                continue
            lines.append(
                f"- {item['ru']}: {item['count']} "
                f"({_percent(item['share'])})"
            )
        lines.extend(["", "Средние когнитивные оценки:"])
        for item in summary["mean_appraisals"]:
            lines.append(f"- {item['ru']}: {_score(item['value'])}")
        lines.append("")

    document = payload.get("document")
    if document is not None and payload["mode"] == "sentences":
        lines.extend(
            _segment_lines(document, "Оценка текста целиком")
        )

    if payload["mode"] == "sentences":
        for segment in payload["segments"]:
            lines.extend(
                _segment_lines(
                    segment,
                    f"Предложение {segment['index'] + 1}",
                )
            )
    else:
        lines.extend(
            _segment_lines(payload["segments"][0], "Результат")
        )

    if not payload["appraisal_trained"]:
        lines.extend([
            "## Примечание",
            "",
            "У выбранного чекпоинта голова когнитивных оценок не обучалась "
            "(вес этой части функции потерь равен 0). "
            "Числа оценок сохранены в разборе, но опираться на них не стоит.",
            "",
        ])

    return "\n".join(lines).rstrip() + "\n"
