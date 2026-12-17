import shutil
import time
import yaml
import torch
import numpy as np
import pandas as pd

from pathlib import Path

from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from tqdm import tqdm

from transformers import (
    AutoTokenizer,
    get_linear_schedule_with_warmup
)

from sklearn.utils.class_weight import (
    compute_class_weight
)

from emotion_dataset import (
    EmotionDataset
)

from multitask_model import (
    MultiTaskRoberta
)

from training.losses import (
    MultiTaskLoss
)

from training.evaluate import (
    evaluate
)

from training.early_stopping import (
    EarlyStopping
)

ROOT = Path(__file__).resolve().parent.parent


# =====================================================
# CONFIG
# =====================================================

with open(
    ROOT / "config.yaml",
    "r",
) as f:

    cfg = yaml.safe_load(f)


# =====================================================
# DEVICE
# =====================================================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("Device:", device)


# =====================================================
# TOKENIZER
# =====================================================

tokenizer = AutoTokenizer.from_pretrained(
    cfg["model_name"]
)


# =====================================================
# DATASETS
# =====================================================

train_dataset = EmotionDataset(
    ROOT / "data" / "processed" / "train.csv",
    tokenizer,
    cfg["max_length"]
)

val_dataset = EmotionDataset(
    ROOT / "data" / "processed" / "val.csv",
    tokenizer,
    cfg["max_length"]
)


train_loader = DataLoader(
    train_dataset,
    batch_size=cfg["batch_size"],
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=cfg["batch_size"],
    shuffle=False
)


# =====================================================
# CLASS WEIGHTS
# =====================================================

train_df = pd.read_csv(
    ROOT / "data" / "processed" / "train.csv"
)

weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(
        train_df["emotion_id"]
    ),
    y=train_df["emotion_id"]
)

weights = torch.tensor(
    weights,
    dtype=torch.float
).to(device)


# =====================================================
# MODEL
# =====================================================

model = MultiTaskRoberta(
    model_name=cfg["model_name"],
    num_appraisals=cfg[
        "num_appraisals"
    ],
    dropout=cfg["dropout"]
)

model.to(device)


# =====================================================
# LOSS
# =====================================================

criterion = MultiTaskLoss(
    class_weights=weights,
    emotion_weight=cfg[
        "emotion_loss_weight"
    ],
    appraisal_weight=cfg[
        "appraisal_loss_weight"
    ],
    label_smoothing=cfg[
        "label_smoothing"
    ]
)


# =====================================================
# OPTIMIZER
# =====================================================

head_params = (
    list(model.emotion_head.parameters())
    + list(model.appraisal_head.parameters())
)

optimizer = torch.optim.AdamW(
    [
        {
            "params": model.encoder.parameters(),
            "lr": cfg["encoder_learning_rate"],
        },
        {
            "params": head_params,
            "lr": cfg["head_learning_rate"],
        },
    ],
    weight_decay=cfg["weight_decay"]
)


# =====================================================
# SCHEDULER
# =====================================================

total_steps = (
    len(train_loader)
    * cfg["epochs"]
)

warmup_steps = int(
    total_steps
    * cfg["warmup_ratio"]
)

scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=warmup_steps,
    num_training_steps=total_steps
)


# =====================================================
# TENSORBOARD
# =====================================================

run_name = cfg["run_name"]

log_dir = ROOT / cfg["log_dir"] / run_name

writer = SummaryWriter(
    log_dir=log_dir
)


# =====================================================
# EARLY STOPPING
# =====================================================

checkpoint_dir = (
    ROOT / cfg["checkpoint_dir"] / run_name
)

checkpoint_dir.mkdir(
    parents=True,
    exist_ok=True
)

checkpoint_path = checkpoint_dir / "best_model.pt"

shutil.copy(
    ROOT / "config.yaml",
    checkpoint_dir / "config.yaml"
)

early_stopping = EarlyStopping(
    patience=cfg["patience"],
    save_path=checkpoint_path
)

# =====================================================
# TRAIN LOOP
# =====================================================

global_step = 0

print(
    f"\nTrain samples: {len(train_dataset)} | "
    f"Val samples: {len(val_dataset)}"
)

stop_metric = cfg["early_stopping_metric"]

print(
    f"Run: {run_name} | "
    f"Epochs: {cfg['epochs']} | "
    f"Batch size: {cfg['batch_size']} | "
    f"Steps per epoch: {len(train_loader)} | "
    f"Total steps: {total_steps}"
)

print(f"Checkpoints: {checkpoint_dir}")

training_start = time.time()

for epoch in range(
    cfg["epochs"]
):

    model.train()

    epoch_loss = 0

    epoch_start = time.time()

    progress_bar = tqdm(
        train_loader,
        desc=f"Epoch {epoch+1}/{cfg['epochs']}",
        unit="batch",
        dynamic_ncols=True
    )

    for step, batch in enumerate(
        progress_bar,
        start=1
    ):
        optimizer.zero_grad()

        input_ids = batch[
            "input_ids"
        ].to(device)

        attention_mask = batch[
            "attention_mask"
        ].to(device)

        emotion_targets = batch[
            "emotion_label"
        ].to(device)

        appraisal_targets = batch[
            "appraisal_labels"
        ].to(device)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        losses = criterion(
            outputs["emotion_logits"],
            emotion_targets,
            outputs["appraisal_scores"],
            appraisal_targets
        )

        loss = losses["loss"]

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            cfg["gradient_clip_norm"]
        )

        optimizer.step()

        scheduler.step()

        epoch_loss += loss.item()

        writer.add_scalar(
            "train/loss",
            loss.item(),
            global_step
        )

        global_step += 1

        encoder_lr, head_lr = scheduler.get_last_lr()

        progress_bar.set_postfix(
            loss=f"{loss.item():.4f}",
            avg_loss=f"{epoch_loss / step:.4f}",
            emo=f"{losses['emotion_loss'].item():.4f}",
            appr=f"{losses['appraisal_loss'].item():.4f}",
            lr_enc=f"{encoder_lr:.2e}",
            lr_head=f"{head_lr:.2e}"
        )

    progress_bar.close()

    avg_loss = (
        epoch_loss
        / len(train_loader)
    )

    print("Validating...")

    metrics = evaluate(
        model,
        val_loader,
        device
    )

    epoch_time = time.time() - epoch_start

    print(
        f"Epoch {epoch+1}/{cfg['epochs']} | "
        f"time: {epoch_time:.1f}s | "
        f"train loss: {avg_loss:.4f} | "
        f"val accuracy: {metrics['accuracy']:.4f} | "
        f"val macro F1: {metrics['macro_f1']:.4f} | "
        f"val MAE: {metrics['mae']:.4f}"
    )

    writer.add_scalar(
        "val/accuracy",
        metrics["accuracy"],
        epoch
    )

    writer.add_scalar(
        "val/macro_f1",
        metrics["macro_f1"],
        epoch
    )

    writer.add_scalar(
        "val/mae",
        metrics["mae"],
        epoch
    )

    early_stopping(
        metrics[stop_metric],
        model
    )

    if early_stopping.counter == 0:

        print(
            f"New best model saved to {checkpoint_path} "
            f"({stop_metric}: {early_stopping.best_score:.4f})"
        )

    if early_stopping.early_stop:

        print(
            "\nEarly stopping triggered."
        )

        break

writer.close()

total_time = time.time() - training_start

print(
    f"\nTraining finished in {total_time / 60:.1f} min. "
    f"Best {stop_metric}: {early_stopping.best_score:.4f}"
)