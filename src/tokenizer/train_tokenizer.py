import os
import sys
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.configs import tiny_gpt as config


tokenizer = Tokenizer(BPE(unk_token = "[UNK]"))
tokenizer.pre_tokenizer = Whitespace()




trainer = BpeTrainer(
    vocab_size=config.vocab_size,
    min_frequency=2,
    special_tokens=["[UNK]", "[PAD]", "[BOS]", "[EOS]"]
)


tokenizer.train(
    files=["src/data/processed/tokenizer_corpus.txt"],
    trainer=trainer
)

tokenizer.save("src/tokenizer/tokenizer.json")

print("Tokenizer saved to src/tokenizer/tokenizer.json")
