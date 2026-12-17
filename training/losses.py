import torch.nn as nn


class MultiTaskLoss(nn.Module):

    def __init__(
        self,
        class_weights=None,
        emotion_weight=1.0,
        appraisal_weight=0.5,
        label_smoothing=0.0
    ):
        super().__init__()

        self.emotion_weight = emotion_weight
        self.appraisal_weight = appraisal_weight

        self.ce_loss = nn.CrossEntropyLoss(
            weight=class_weights,
            label_smoothing=label_smoothing
        )

        self.mse_loss = nn.MSELoss()

    def forward(
        self,
        emotion_logits,
        emotion_targets,
        appraisal_preds,
        appraisal_targets
    ):

        emotion_loss = self.ce_loss(
            emotion_logits,
            emotion_targets
        )

        appraisal_loss = self.mse_loss(
            appraisal_preds,
            appraisal_targets
        )

        total_loss = (
            self.emotion_weight * emotion_loss
            +
            self.appraisal_weight * appraisal_loss
        )

        return {
            "loss": total_loss,
            "emotion_loss": emotion_loss,
            "appraisal_loss": appraisal_loss
        }