import os
import sys
import json
from pathlib import Path

import pyarrow.parquet as pq

sys.path.append(os.path.abspath("."))

from src.data.cleaners.cleaner import clean_text


RAW_DIR = Path("src/data/raw")
OUT_DIR = Path("src/data/processed")

OUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUT_DIR / "instruction_corpus.txt"


TEXT_KEYS = [
    "question",
    "answer",
    "problem",
    "solution",
    "prompt",
    "response",
    "instruction",
    "output",
    "code",
    "text",
]


def format_math_sample(question, answer):
    return f"""Question:
{question}

Reasoning:
Let's solve this step by step.

Answer:
{answer}
"""


def read_parquet_file(path):
    try:
        pf = pq.ParquetFile(path)
    except Exception:
        return

    columns = [c for c in TEXT_KEYS if c in pf.schema.names]

    if not columns:
        return

    for batch in pf.iter_batches(batch_size=1000, columns=columns):
        data = batch.to_pydict()
        rows = len(next(iter(data.values())))

        for i in range(rows):
            row = {col: data[col][i] for col in columns}

            question = row.get("question") or row.get("problem") or row.get("prompt") or row.get("instruction")
            answer = row.get("answer") or row.get("solution") or row.get("response") or row.get("output") or row.get("code")

            if question and answer:
                yield format_math_sample(
                    clean_text(question),
                    clean_text(answer),
                )


def main():
    total = 0

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for folder in [
            RAW_DIR / "math",
            RAW_DIR / "code",
            RAW_DIR / "reasoning",
        ]:
            if not folder.exists():
                continue

            print(f"Reading {folder}")

            for file_path in folder.rglob("*.parquet"):
                count = 0

                for sample in read_parquet_file(file_path):
                    f.write(sample)
                    f.write("\n\n")
                    total += 1
                    count += 1

                if count > 0:
                    print(f"{file_path} -> {count} samples")

    print(f"Saved {total} instruction samples to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()