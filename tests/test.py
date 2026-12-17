# evaluation/test.py

import yaml
import torch
from pathlib import Path
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from emotion_dataset import EmotionDataset
from multitask_model import MultiTaskRoberta
from training.evaluate import evaluate

ROOT = Path(__file__).resolve().parent.parent


with open(ROOT / "config.yaml", "r") as f:
    cfg = yaml.safe_load(f)

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

tokenizer = AutoTokenizer.from_pretrained(
    cfg["model_name"]
)

test_dataset = EmotionDataset(
    ROOT / "data" / "processed" / "test.csv",
    tokenizer,
    cfg["max_length"]
)

test_loader = DataLoader(
    test_dataset,
    batch_size=cfg["batch_size"],
    shuffle=False
)

model = MultiTaskRoberta(
    model_name=cfg["model_name"],
    num_appraisals=cfg["num_appraisals"]
)

model.load_state_dict(
    torch.load(
        ROOT / "training" / "checkpoints" / "best_model.pt",
        map_location=device
    )
)

model.to(device)

results = evaluate(
    model,
    test_loader,
    device
)

print("\nTEST RESULTS")
print("=" * 40)

for k, v in results.items():
    print(f"{k}: {v:.4f}")