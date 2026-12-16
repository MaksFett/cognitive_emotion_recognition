import csv
import re
from pathlib import Path

import pandas as pd

DST = "data/raw/ruISEAR_appraisals_automated_continous.tsv"
CHUNKS_DIR = Path("translation/chunks")

MASK = r"(?:\.\.\.|…)"
# Modifiers agreeing with the hidden emotion noun reveal its gender (страх / радость / отвращение).
MODIFIER_RE = re.compile(
    r"\b(?!чувствую\b)([А-Яа-яЁё]+(?:ый|ий|ой|ая|яя|ую|юю|ое|ее|ого|его)|такую|такой|такое|такая|этот|эта|эту|"
    r"свой|свою|своё|мой|мою|моё|весь|всю|какой|какую|какое)\s+" + MASK,
    re.IGNORECASE,
)
# Past-tense verbs right after a mask agree with it in gender as well.
VERB_RE = re.compile(MASK + r"\s+(?:[а-яё]+\s+)?[а-яё]+(?:л|ла|ло)\b", re.IGNORECASE)
SLASH_RE = re.compile(r"[А-Яа-яЁё]/[А-Яа-яЁё]")

ru = pd.read_csv(DST, sep="\t", quoting=csv.QUOTE_NONE, dtype=str, keep_default_na=False)

location = {}
for path in sorted(CHUNKS_DIR.glob("chunk_*.ru.tsv")):
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if lineno > 1 and line.strip():
            location[int(line.split("\t", 1)[0])] = f"{path.name}:{lineno}"

hits = 0
for i, s in enumerate(ru.Sentence):
    for kind, rx in (("MOD", MODIFIER_RE), ("VERB", VERB_RE), ("SLASH", SLASH_RE)):
        for m in rx.finditer(s):
            start = max(0, m.start() - 30)
            print(f"{kind}\t{i}\t{location[i]}\t{ru.Prior_Emotion[i]}\t{s[start:m.end() + 20]}")
            hits += 1
print("hits", hits)
