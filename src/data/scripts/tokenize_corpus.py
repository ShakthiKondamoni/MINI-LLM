import os
import sys
import numpy as np
from pathlib import Path
from tokenizers import Tokenizer

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))

from src.configs import tiny_gpt as config


TOKENIZER_PATH = "src/tokenizer/tokenizer.json"

TRAIN_TXT = Path("src/data/processed/train.txt")
VAL_TXT = Path("src/data/processed/validation.txt")

TRAIN_BIN = Path("src/data/processed/train.bin")
VAL_BIN = Path("src/data/processed/validation.bin")


# Maximum number of tokens to save
MAX_TOKENS = config.max_train_tokens


def tokenize_file(input_path: Path, output_path: Path):

    tokenizer = Tokenizer.from_file(TOKENIZER_PATH)

    vocab_size = tokenizer.get_vocab_size()

    dtype = np.uint16 if vocab_size <= 65535 else np.uint32

    eos_id = tokenizer.token_to_id("[EOS]")

    print("=" * 70)
    print(f"Input File : {input_path}")
    print(f"Output File: {output_path}")
    print(f"Vocabulary : {vocab_size}")
    print(f"Max Tokens : {MAX_TOKENS:,}")
    print("=" * 70)

    total_tokens = 0

    with open(input_path, "r", encoding="utf-8", errors="ignore") as f_in, \
         open(output_path, "wb") as f_out:

        for line in f_in:

            line = line.strip()

            if not line:
                continue

            ids = tokenizer.encode(line).ids

            if eos_id is not None:
                ids.append(eos_id)

            # --------------------------------------------------
            # Stop once we reach the configured token budget
            # --------------------------------------------------

            remaining = MAX_TOKENS - total_tokens

            if remaining <= 0:
                print(f"\nReached token limit ({MAX_TOKENS:,})")
                break

            if len(ids) > remaining:
                ids = ids[:remaining]

            arr = np.asarray(ids, dtype=dtype)

            arr.tofile(f_out)

            total_tokens += len(ids)

            if total_tokens % 1_000_000 < len(ids):
                print(f"Processed {total_tokens:,} tokens")

    print("\nFinished.")
    print(f"Saved: {output_path}")
    print(f"Total Tokens Written: {total_tokens:,}\n")


def main():

    os.makedirs("src/data/processed", exist_ok=True)

    tokenize_file(TRAIN_TXT, TRAIN_BIN)

    tokenize_file(VAL_TXT, VAL_BIN)


if __name__ == "__main__":
    main()