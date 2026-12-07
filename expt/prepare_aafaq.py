"""Build leak-free AAFAQ train/test CSVs from expt/AAFAQ/AAFAQ.csv.

Questions are deduplicated on a normalized form (NFKC, no diacritics/tatweel,
unified alef/yaa/taa-marbuta, punctuation and whitespace removed), keeping the
first occurrence. The deduplicated rows are shuffled with seed 42 and split
80/20. List is written as 0/1 integers so it matches its ordinal 0|1 output spec.
"""

import os
import re
import unicodedata

import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.join(ROOT, "AAFAQ", "AAFAQ.csv")
OUT_DIR = os.path.join(ROOT, "data", "AAFAQ")
INPUT_COL = "QuestionText"
TARGETS = ["QuestionParticle", "QuestionParticleType", "QuestionType", "List", "AnswerType", "Intent",
           "CognitiveLevel", "Category", "Subjectivity", "TemporalContext", "PurposeContext"]
SEED = 42
TRAIN_FRACTION = 0.8
MIN_TRAIN, MIN_TEST = 400, 250


def normalize_question(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text))
    text = re.sub(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]", "", text)
    text = re.sub(r"[إأآٱ]", "ا", text).replace("ى", "ي").replace("ة", "ه")
    return re.sub(r"[\W_]", "", text).casefold()


def main() -> None:
    df = pd.read_csv(SOURCE, encoding="utf-8")[[INPUT_COL] + TARGETS]
    for col in [INPUT_COL] + TARGETS:
        if df[col].dtype == object:
            df[col] = df[col].str.strip()
    df = df.dropna(subset=[INPUT_COL] + TARGETS)
    df["List"] = df["List"].map({True: 1, False: 0, "True": 1, "False": 0, "TRUE": 1, "FALSE": 0}).astype(int)

    keys = df[INPUT_COL].map(normalize_question)
    df = df[(keys != "") & ~keys.duplicated(keep="first")].reset_index(drop=True)

    shuffled = df.sample(frac=1, random_state=SEED).reset_index(drop=True)
    n_train = int(len(shuffled) * TRAIN_FRACTION)
    train, test = shuffled.iloc[:n_train], shuffled.iloc[n_train:]

    train_keys = set(train[INPUT_COL].map(normalize_question))
    test_keys = set(test[INPUT_COL].map(normalize_question))
    assert len(train_keys) == len(train) and len(test_keys) == len(test), "duplicate question within a split"
    assert train_keys.isdisjoint(test_keys), "train/test question overlap"
    assert len(train) >= MIN_TRAIN and len(test) >= MIN_TEST, (len(train), len(test))

    os.makedirs(OUT_DIR, exist_ok=True)
    train.to_csv(os.path.join(OUT_DIR, "AAFAQ-train.csv"), index=False, encoding="utf-8")
    test.to_csv(os.path.join(OUT_DIR, "AAFAQ-test.csv"), index=False, encoding="utf-8")
    print(f"source rows: {len(keys)}, deduplicated: {len(df)}, train: {len(train)}, test: {len(test)}")


if __name__ == "__main__":
    main()
