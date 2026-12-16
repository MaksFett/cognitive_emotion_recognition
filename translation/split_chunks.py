import csv
from pathlib import Path

import pandas as pd

SRC = "data/raw/enISEAR_appraisals_automated_continous.tsv"
CHUNKS_DIR = Path("translation/chunks")
N_CHUNKS = 10

CHUNKS_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(SRC, sep="\t", quoting=csv.QUOTE_NONE, dtype=str, keep_default_na=False)
df.insert(0, "id", range(len(df)))

chunk_size = -(-len(df) // N_CHUNKS)
for i in range(N_CHUNKS):
    part = df.iloc[i * chunk_size:(i + 1) * chunk_size]
    with open(CHUNKS_DIR / f"chunk_{i:02d}.en.tsv", "w", encoding="utf-8", newline="\n") as f:
        f.write("id\tPrior_Emotion\tSentence\n")
        for row in part.itertuples(index=False):
            f.write(f"{row.id}\t{row.Prior_Emotion}\t{row.Sentence}\n")
    print(i, part.id.min(), part.id.max())
