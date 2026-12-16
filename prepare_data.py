import pandas as pd

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import MinMaxScaler

import joblib


# =====================================================
# CONFIG
# =====================================================

INPUT_FILE = "data/raw/enISEAR_appraisals_automated_continous.tsv"

OUTPUT_DIR = Path("data/processed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42


# =====================================================
# LOAD
# =====================================================

df = pd.read_csv(
    INPUT_FILE,
    sep="\t"
)

print(f"Dataset shape: {df.shape}")


# =====================================================
# CLEAN
# =====================================================

df = df.dropna(subset=["Sentence", "Prior_Emotion"])

df["Sentence"] = (
    df["Sentence"]
    .astype(str)
    .str.strip()
)

df = df[df["Sentence"] != ""]

print(f"After cleaning: {df.shape}")


# =====================================================
# APPRAISAL COLUMNS
# =====================================================

APPRAISAL_COLUMNS = [
    "Attention",
    "Certainty",
    "Effort",
    "Pleasantness",
    "Responsibility/Control",
    "Situational Control"
]

for col in APPRAISAL_COLUMNS:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.dropna(subset=APPRAISAL_COLUMNS)


# =====================================================
# EMOTION ENCODING
# =====================================================

label_encoder = LabelEncoder()

df["emotion_id"] = label_encoder.fit_transform(
    df["Prior_Emotion"]
)

print("\nEmotion mapping:")

for emotion, idx in zip(
        label_encoder.classes_,
        range(len(label_encoder.classes_))
):
    print(f"{idx}: {emotion}")


joblib.dump(
    label_encoder,
    "label_encoder.pkl"
)


# =====================================================
# APPRAISAL NORMALIZATION
# =====================================================

scaler = MinMaxScaler()

df[APPRAISAL_COLUMNS] = scaler.fit_transform(
    df[APPRAISAL_COLUMNS]
)

joblib.dump(
    scaler,
    "scaler.pkl"
)


# =====================================================
# TRAIN / VAL / TEST SPLIT
# =====================================================

train_df, temp_df = train_test_split(
    df,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=df["emotion_id"]
)

val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=RANDOM_STATE,
    stratify=temp_df["emotion_id"]
)

print("\nSplit sizes:")

print("Train:", len(train_df))
print("Val:", len(val_df))
print("Test:", len(test_df))


# =====================================================
# SAVE
# =====================================================

train_df.to_csv(
    OUTPUT_DIR / "train.csv",
    index=False
)

val_df.to_csv(
    OUTPUT_DIR / "val.csv",
    index=False
)

test_df.to_csv(
    OUTPUT_DIR / "test.csv",
    index=False
)

print("\nDone.")