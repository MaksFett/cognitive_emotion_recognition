import torch
import numpy as np

from training.metrics import (
    classification_metrics,
    appraisal_metrics
)


def evaluate(
    model,
    dataloader,
    device
):

    model.eval()

    emotion_true = []
    emotion_pred = []

    appraisal_true = []
    appraisal_pred = []

    with torch.no_grad():

        for batch in dataloader:

            input_ids = batch[
                "input_ids"
            ].to(device)

            attention_mask = batch[
                "attention_mask"
            ].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            preds = torch.argmax(
                outputs["emotion_logits"],
                dim=1
            )

            emotion_true.extend(
                batch["emotion_label"].numpy()
            )

            emotion_pred.extend(
                preds.cpu().numpy()
            )

            appraisal_true.append(
                batch[
                    "appraisal_labels"
                ].numpy()
            )

            appraisal_pred.append(
                outputs[
                    "appraisal_scores"
                ].cpu().numpy()
            )

    appraisal_true = np.concatenate(
        appraisal_true
    )

    appraisal_pred = np.concatenate(
        appraisal_pred
    )

    emotion_results = classification_metrics(
        emotion_true,
        emotion_pred
    )

    appraisal_results = appraisal_metrics(
        appraisal_true,
        appraisal_pred
    )

    return {

        **emotion_results,

        **appraisal_results
    }