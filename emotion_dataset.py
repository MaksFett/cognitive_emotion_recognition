import torch
import pandas as pd

from torch.utils.data import Dataset


APPRAISAL_COLUMNS = [
    "Attention",
    "Certainty",
    "Effort",
    "Pleasantness",
    "Responsibility/Control",
    "Situational Control"
]


class EmotionDataset(Dataset):

    def __init__(
        self,
        csv_path,
        tokenizer,
        max_length=128
    ):

        self.df = pd.read_csv(csv_path)

        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):

        row = self.df.iloc[idx]

        text = str(row["Sentence"])

        encoding = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt"
        )

        appraisal_targets = row[
            APPRAISAL_COLUMNS
        ].values.astype("float32")

        return {

            "input_ids":
                encoding["input_ids"].squeeze(0),

            "attention_mask":
                encoding["attention_mask"].squeeze(0),

            "emotion_label":
                torch.tensor(
                    row["emotion_id"],
                    dtype=torch.long
                ),

            "appraisal_labels":
                torch.tensor(
                    appraisal_targets,
                    dtype=torch.float32
                )
        }