import json
import random
from pathlib import Path

import pandas as pd


RAW_DIR = Path("src/data/raw")
PROCESSED_DIR = Path("src/data/processed")

TOKENIZER_CORPUS = PROCESSED_DIR / "tokenizer_corpus.txt"
TRAIN_FILE = PROCESSED_DIR / "train.txt"
VAL_FILE = PROCESSED_DIR / "validation.txt"

TEXT_COLUMNS = [
    "text",
    "content",
    "body",
    "article",
    "question",
    "answer",
    "solution",
    "prompt",
    "response",
    "instruction",
    "output",
    "code",
    "docstring",
    "func_documentation_string",
    "func_code_string",
]


def clean_text(text: str) -> str:
    text = str(text)
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")
    text = text.replace("\t", " ")
    text = "\n".join(line.strip() for line in text.splitlines())
    text = "\n".join(line for line in text.splitlines() if line)
    return text.strip()


def extract_from_dict(obj: dict) -> str:
    text_parts = []

    for key in TEXT_COLUMNS:
        if key in obj and obj[key]:
            text_parts.append(str(obj[key]))

    return clean_text("\n".join(text_parts))


def read_txt(file_path: Path):
    text = file_path.read_text(encoding="utf-8", errors="ignore")
    text = clean_text(text)
    return [text] if text else []


def read_jsonl(file_path: Path):
    texts = []

    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    text = extract_from_dict(obj)
                    if text:
                        texts.append(text)
            except json.JSONDecodeError:
                continue

    return texts


def read_json(file_path: Path):
    texts = []

    try:
        obj = json.loads(file_path.read_text(encoding="utf-8", errors="ignore"))
    except json.JSONDecodeError:
        return texts

    if isinstance(obj, list):
        for item in obj:
            if isinstance(item, dict):
                text = extract_from_dict(item)
                if text:
                    texts.append(text)

    elif isinstance(obj, dict):
        text = extract_from_dict(obj)
        if text:
            texts.append(text)

    return texts


def read_parquet(file_path: Path):
    texts = []

    try:
        df = pd.read_parquet(file_path)
    except Exception as e:
        print(f"[WARN] Could not read parquet {file_path}: {e}")
        return texts

    available_columns = [col for col in TEXT_COLUMNS if col in df.columns]

    if not available_columns:
        print(f"[WARN] No usable text columns in {file_path}")
        print(f"       Columns found: {list(df.columns)}")
        return texts

    for _, row in df.iterrows():
        text_parts = []

        for col in available_columns:
            value = row[col]

            if pd.notna(value):
                text_parts.append(str(value))

        text = clean_text("\n".join(text_parts))

        if text:
            texts.append(text)

    return texts


def read_text_files(folder: Path):
    texts = []

    if not folder.exists():
        return texts

    supported_extensions = [".txt", ".json", ".jsonl", ".parquet"]

    for file_path in folder.rglob("*"):
        if not file_path.is_file():
            continue

        suffix = file_path.suffix.lower()

        if suffix not in supported_extensions:
            continue

        try:
            if suffix == ".txt":
                file_texts = read_txt(file_path)

            elif suffix == ".jsonl":
                file_texts = read_jsonl(file_path)

            elif suffix == ".json":
                file_texts = read_json(file_path)

            elif suffix == ".parquet":
                file_texts = read_parquet(file_path)

            else:
                file_texts = []

            texts.extend(file_texts)

        except Exception as e:
            print(f"[WARN] Failed reading {file_path}: {e}")
            continue

    return texts


def format_sample(category: str, text: str) -> str:
    return f"### CATEGORY: {category.upper()}\n{text}\n"


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    all_samples = []

    dataset_folders = {
        "general": RAW_DIR / "general",
        "math": RAW_DIR / "math",
        "code": RAW_DIR / "code",
        "reasoning": RAW_DIR / "reasoning",
        "wikipedia": RAW_DIR / "wikipedia",
        "gamedev": RAW_DIR / "gamedev",
        "superheroes": RAW_DIR / "superheroes",
    }

    for category, folder in dataset_folders.items():
        print(f"Reading {category} data from {folder}")

        texts = read_text_files(folder)

        print(f"Found {len(texts)} samples for {category}")

        for text in texts:
            all_samples.append(format_sample(category, text))

    if not all_samples:
        print("No samples found. Check your raw dataset folders.")
        return

    random.seed(42)
    random.shuffle(all_samples)

    split_idx = int(0.95 * len(all_samples))

    train_samples = all_samples[:split_idx]
    val_samples = all_samples[split_idx:]

    TOKENIZER_CORPUS.write_text("\n\n".join(all_samples), encoding="utf-8")
    TRAIN_FILE.write_text("\n\n".join(train_samples), encoding="utf-8")
    VAL_FILE.write_text("\n\n".join(val_samples), encoding="utf-8")

    print("Preprocessing complete.")
    print(f"Total samples: {len(all_samples)}")
    print(f"Train samples: {len(train_samples)}")
    print(f"Validation samples: {len(val_samples)}")
    print(f"Saved tokenizer corpus to: {TOKENIZER_CORPUS}")
    print(f"Saved train file to: {TRAIN_FILE}")
    print(f"Saved validation file to: {VAL_FILE}")


if __name__ == "__main__":
    main()