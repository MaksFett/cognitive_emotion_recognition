from transformers import AutoTokenizer

from emotion_dataset import EmotionDataset


tokenizer = AutoTokenizer.from_pretrained(
    "roberta-base"
)

dataset = EmotionDataset(
    csv_path="../data/processed/train.csv",
    tokenizer=tokenizer
)

sample = dataset[0]

for k, v in sample.items():
    print(k)

    if hasattr(v, "shape"):
        print(v.shape)
    else:
        print(v)