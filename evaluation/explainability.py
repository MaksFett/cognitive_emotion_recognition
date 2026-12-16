from dataclasses import dataclass


APPRAISAL_NAMES = [
    "Attention",
    "Certainty",
    "Effort",
    "Pleasantness",
    "Responsibility/Control",
    "Situational Control"
]


@dataclass
class ExplanationConfig:

    high_threshold: float = 0.70
    low_threshold: float = 0.30


def _level(
    value,
    config
):
    """
    Convert a normalized appraisal value
    into a qualitative level.
    """

    if value >= config.high_threshold:
        return "high"

    if value <= config.low_threshold:
        return "low"

    return "moderate"


def _describe_appraisal(
    name,
    value,
    config
):
    """
    Generate a short natural-language description
    of one appraisal factor.
    """

    level = _level(
        value,
        config
    )

    descriptions = {

        "Attention": {
            "high":
                "The event strongly captured attention.",
            "moderate":
                "The event received a moderate level of attention.",
            "low":
                "The event received relatively little attention."
        },

        "Certainty": {
            "high":
                "The situation is perceived with high certainty.",
            "moderate":
                "The situation is perceived with moderate certainty.",
            "low":
                "The situation is perceived with relatively low certainty."
        },

        "Effort": {
            "high":
                "The situation is associated with high effort.",
            "moderate":
                "The situation is associated with moderate effort.",
            "low":
                "The situation requires relatively little effort."
        },

        "Pleasantness": {
            "high":
                "The situation is perceived as pleasant.",
            "moderate":
                "The situation has a moderate pleasantness appraisal.",
            "low":
                "The situation is perceived as unpleasant."
        },

        "Responsibility/Control": {
            "high":
                "Responsibility or control is strongly attributed.",
            "moderate":
                "Responsibility or control is moderately attributed.",
            "low":
                "Little responsibility or control is attributed."
        },

        "Situational Control": {
            "high":
                "The situation is perceived as highly controllable.",
            "moderate":
                "The situation is perceived as moderately controllable.",
            "low":
                "The situation is perceived as relatively uncontrollable."
        }
    }

    return descriptions[name][level]


def _dominant_appraisals(
    appraisal_scores,
    appraisal_names,
    config,
    top_k=3
):
    """
    Return the strongest appraisal dimensions.
    """

    pairs = list(
        zip(
            appraisal_names,
            appraisal_scores
        )
    )

    pairs.sort(
        key=lambda x: x[1],
        reverse=True
    )

    return pairs[:top_k]


def _emotion_appraisal_interpretation(
    emotion,
    appraisal_scores,
    appraisal_names,
    config
):
    """
    Generate a simple rule-based interpretation
    connecting predicted emotion and appraisals.

    This is an interpretation layer, not an additional
    learned model.
    """

    scores = dict(
        zip(
            appraisal_names,
            appraisal_scores
        )
    )

    emotion_lower = emotion.lower()

    explanations = []

    if (
        emotion_lower == "anger"
        and scores.get(
            "Responsibility/Control", 0
        ) >= config.high_threshold
        and scores.get(
            "Certainty", 0
        ) >= config.high_threshold
    ):
        explanations.append(
            "The appraisal pattern is consistent "
            "with anger involving strong responsibility/control "
            "and high certainty."
        )

    elif (
        emotion_lower == "fear"
        and scores.get(
            "Situational Control", 1
        ) <= config.low_threshold
    ):
        explanations.append(
            "The appraisal pattern is consistent "
            "with fear associated with low situational control."
        )

    elif (
        emotion_lower == "joy"
        and scores.get(
            "Pleasantness", 0
        ) >= config.high_threshold
    ):
        explanations.append(
            "The appraisal pattern is consistent "
            "with joy associated with high pleasantness."
        )

    elif (
        emotion_lower == "sadness"
        and scores.get(
            "Pleasantness", 1
        ) <= config.low_threshold
    ):
        explanations.append(
            "The appraisal pattern is consistent "
            "with sadness associated with low pleasantness."
        )

    elif (
        emotion_lower == "guilt"
        and scores.get(
            "Responsibility/Control", 0
        ) >= config.high_threshold
    ):
        explanations.append(
            "The appraisal pattern is consistent "
            "with guilt involving high responsibility/control."
        )

    elif (
        emotion_lower == "shame"
        and scores.get(
            "Responsibility/Control", 0
        ) >= config.high_threshold
    ):
        explanations.append(
            "The appraisal pattern is consistent "
            "with shame involving high responsibility/control."
        )

    elif (
        emotion_lower == "disgust"
        and scores.get(
            "Pleasantness", 1
        ) <= config.low_threshold
    ):
        explanations.append(
            "The appraisal pattern is consistent "
            "with disgust associated with low pleasantness."
        )

    return explanations


def generate_explanation(
    emotion,
    emotion_probability,
    appraisal_scores,
    appraisal_names=APPRAISAL_NAMES,
    config=None,
    top_k=3
):
    """
    Generate a complete human-readable explanation.

    Parameters
    ----------
    emotion : str
        Predicted emotion.

    emotion_probability : float
        Probability of predicted emotion.

    appraisal_scores : array-like
        Predicted normalized appraisal scores.

    appraisal_names : list[str]
        Appraisal dimensions.

    config : ExplanationConfig
        Threshold configuration.

    top_k : int
        Number of strongest appraisals to report.

    Returns
    -------
    str
        Explanation.
    """

    if config is None:
        config = ExplanationConfig()

    if len(appraisal_scores) != len(
        appraisal_names
    ):
        raise ValueError(
            "Number of appraisal scores must "
            "match number of appraisal names."
        )

    lines = []

    lines.append(
        f"Predicted emotion: {emotion} "
        f"({emotion_probability:.2%})"
    )

    lines.append("")

    lines.append(
        "Appraisal profile:"
    )

    for name, score in zip(
        appraisal_names,
        appraisal_scores
    ):

        lines.append(
            f"- {name}: "
            f"{score:.3f} "
            f"({_level(score, config)})"
        )

    lines.append("")

    lines.append(
        "Dominant appraisals:"
    )

    for name, score in _dominant_appraisals(
        appraisal_scores,
        appraisal_names,
        config,
        top_k
    ):

        lines.append(
            f"- {name}: {score:.3f}"
        )

    lines.append("")

    lines.append(
        "Interpretation:"
    )

    for name, score in zip(
        appraisal_names,
        appraisal_scores
    ):

        if (
            score >= config.high_threshold
            or score <= config.low_threshold
        ):

            lines.append(
                "- "
                + _describe_appraisal(
                    name,
                    score,
                    config
                )
            )

    rule_explanations = (
        _emotion_appraisal_interpretation(
            emotion,
            appraisal_scores,
            appraisal_names,
            config
        )
    )

    for explanation in rule_explanations:

        lines.append(
            "- " + explanation
        )

    return "\n".join(lines)