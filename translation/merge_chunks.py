import csv
import re
from pathlib import Path

import pandas as pd

SRC = "data/raw/enISEAR_appraisals_automated_continous.tsv"
DST = "data/raw/ruISEAR_appraisals_automated_continous.tsv"
CHUNKS_DIR = Path("translation/chunks")

MASK_RE = re.compile(r"\.\.\.|…")
EN_EMOTION_RE = re.compile(
    r"\b(fear|afraid|scared|frighten|terrif|anx|panic|shame|ashamed|embarrass|guilt|disgust|"
    r"sad|sorrow|grief|upset|depress|joy|happ|delight|glad|anger|angry|furious|annoy|rage|mad)",
    re.IGNORECASE,
)
RU_EMOTION_RE = re.compile(
    r"(страх|бо[яю]|испуг|напуга|ужас|паник|трев|стыд|стыж|смущ|неловк|вин[аыуеo]|винов|отвращ|омерз|"
    r"противн|мерз|грус|печал|гор[еюя]\b|расстро|тоск|радост|рад\b|рада\b|счаст|восторг|гнев|зл[оиаы]|"
    r"ярост|бешен|раздраж|возмущ)",
    re.IGNORECASE,
)

src = pd.read_csv(SRC, sep="\t", quoting=csv.QUOTE_NONE, dtype=str, keep_default_na=False)

parts = []
for path in sorted(CHUNKS_DIR.glob("chunk_*.ru.tsv")):
    with open(path, encoding="utf-8") as f:
        lines = [line.rstrip("\r\n") for line in f if line.strip()]
    assert lines[0] == "id\tSentence", (path, lines[0])
    for line in lines[1:]:
        idx, sentence = line.split("\t", 1)
        assert "\t" not in sentence, (path, idx)
        parts.append((int(idx), sentence.strip()))

ru = dict(parts)
assert len(parts) == len(ru), "duplicate ids"
missing = sorted(set(range(len(src))) - set(ru))
extra = sorted(set(ru) - set(range(len(src))))
assert not missing and not extra, (missing, extra)

problems = []
leaks = []
for i, row in src.iterrows():
    en, tr = row.Sentence, ru[i]
    if len(MASK_RE.findall(en)) != len(MASK_RE.findall(tr)):
        problems.append((i, "mask count", en, tr))
    if '"' in tr:
        problems.append((i, "double quote", en, tr))
    if not tr:
        problems.append((i, "empty", en, tr))
    latin = re.findall(r"[A-Za-z]{3,}", tr)
    if latin:
        problems.append((i, f"latin: {latin}", en, tr))
    if RU_EMOTION_RE.search(tr) and not EN_EMOTION_RE.search(en):
        leaks.append((i, row.Prior_Emotion, RU_EMOTION_RE.findall(tr), en, tr))

out = src.copy()
out["Sentence"] = [ru[i] for i in range(len(src))]
with open(DST, "w", encoding="utf-8", newline="") as f:
    out.to_csv(f, sep="\t", index=False, quoting=csv.QUOTE_NONE, lineterminator="\r\n")

check = pd.read_csv(DST, sep="\t")
orig = pd.read_csv(SRC, sep="\t")
assert check.shape == orig.shape
assert (check.drop(columns="Sentence").equals(orig.drop(columns="Sentence")))

print(f"written {DST}: {check.shape}")
print(f"problems: {len(problems)}")
for p in problems:
    print(" ", p)
print(f"possible emotion-word leaks: {len(leaks)}")
for leak in leaks:
    print(" ", leak)
fem = out.Sentence.str.contains(r"\b(?:почувствовала|была|испытала|чувствовала)\b").sum()
print(f"feminine-voice rows: {fem}")
