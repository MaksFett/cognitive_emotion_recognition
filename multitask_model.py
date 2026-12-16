import torch.nn as nn

from transformers import AutoModel


class MultiTaskRoberta(nn.Module):

    def __init__(
        self,
        model_name="roberta-base",
        num_emotions=7,
        num_appraisals=6,
        dropout=0.1
    ):
        super().__init__()

        self.encoder = AutoModel.from_pretrained(
            model_name
        )

        hidden_size = self.encoder.config.hidden_size

        # =====================================
        # Emotion Head
        # =====================================

        self.emotion_head = nn.Sequential(
            nn.Linear(hidden_size, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_emotions)
        )

        # =====================================
        # Appraisal Head
        # =====================================

        self.appraisal_head = nn.Sequential(
            nn.Linear(hidden_size, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_appraisals),
            nn.Sigmoid()
        )

    def forward(
        self,
        input_ids,
        attention_mask
    ):

        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        hidden_state = outputs.last_hidden_state

        cls_embedding = hidden_state[:, 0]

        emotion_logits = self.emotion_head(
            cls_embedding
        )

        appraisal_scores = self.appraisal_head(
            cls_embedding
        )

        return {
            "emotion_logits": emotion_logits,
            "appraisal_scores": appraisal_scores
        }