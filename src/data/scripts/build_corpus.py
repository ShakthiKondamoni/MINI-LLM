import os
import sys
import random
from pathlib import Path

sys.path.append(os.path.abspath("."))

from src.data.readers.txt_reader import TxtReader
from src.data.readers.json_reader import JsonReader
from src.data.readers.jsonl_reader import JsonlReader
from src.data.readers.parquet_reader import ParquetReader
from src.data.cleaners.cleaner import clean_text
from src.data.writers.corpus_writer import CorpusWriter


RAW_DIR = Path("src/data/raw")
PROCESSED_DIR = Path("src/data/processed")

TOKENIZER_CORPUS = PROCESSED_DIR / "tokenizer_corpus.txt"
TRAIN_FILE = PROCESSED_DIR / "train.txt"
VAL_FILE = PROCESSED_DIR / "validation.txt"


DATASET_FOLDERS = {
    "general": RAW_DIR / "general",
    "math": RAW_DIR / "math",
    "code": RAW_DIR / "code",
    "reasoning": RAW_DIR / "reasoning",
    "gamedev": RAW_DIR / "gamedev",
    "wikipedia": RAW_DIR / "wikipedia",
}


def get_reader(file_path: Path):
    suffix = file_path.suffix.lower()

    if suffix == ".txt":
        return TxtReader(file_path)

    if suffix == ".json":
        return JsonReader(file_path)

    if suffix == ".jsonl":
        return JsonlReader(file_path)

    if suffix == ".parquet":
        return ParquetReader(file_path, batch_size=1000)

    return None


def iter_samples():
    for category, folder in DATASET_FOLDERS.items():
        if not folder.exists():
            continue

        print(f"[READING] {category}: {folder}")

        for file_path in folder.rglob("*"):
            if not file_path.is_file():
                continue

            reader = get_reader(file_path)
            if reader is None:
                continue

            count = 0

            for sample in reader.read():
                text = clean_text(sample["text"])

                if len(text) < 50:
                    continue

                count += 1

                yield {
                    "text": text,
                    "category": category,
                    "source": sample["source"],
                }

            if count > 0:
                print(f"  {file_path} -> {count} samples")


def main():
    random.seed(42)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    tokenizer_writer = CorpusWriter(TOKENIZER_CORPUS)
    train_writer = CorpusWriter(TRAIN_FILE)
    val_writer = CorpusWriter(VAL_FILE)

    total = 0
    train_count = 0
    val_count = 0

    for sample in iter_samples():
        total += 1

        tokenizer_writer.write(
            sample["text"],
            sample["category"],
            sample["source"]
        )

        if random.random() < 0.95:
            train_writer.write(
                sample["text"],
                sample["category"],
                sample["source"]
            )
            train_count += 1
        else:
            val_writer.write(
                sample["text"],
                sample["category"],
                sample["source"]
            )
            val_count += 1

        if total % 10000 == 0:
            print(f"[PROGRESS] {total} samples processed")

    tokenizer_writer.close()
    train_writer.close()
    val_writer.close()

    print("Corpus build complete.")
    print(f"Total samples: {total}")
    print(f"Train samples: {train_count}")
    print(f"Validation samples: {val_count}")
    print(f"Tokenizer corpus: {TOKENIZER_CORPUS}")
    print(f"Train file: {TRAIN_FILE}")
    print(f"Validation file: {VAL_FILE}")


if __name__ == "__main__":
    main()