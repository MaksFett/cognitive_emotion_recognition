from transformers import AutoTokenizer
from pathlib import Path
from emotion_dataset import EmotionDataset


ROOT = Path(__file__).resolve().parent.parent

tokenizer = AutoTokenizer.from_pretrained(
    "roberta-base"
)

dataset = EmotionDataset(
    csv_path=ROOT / "data" / "processed" / "train.csv",
    tokenizer=tokenizer
)

sample = dataset[0]

for k, v in sample.items():
    print(k)

    if hasattr(v, "shape"):
        print(v.shape)
    else:
        print(v)