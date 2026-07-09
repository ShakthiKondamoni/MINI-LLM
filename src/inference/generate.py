import os
import sys
import torch
from tokenizers import Tokenizer

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.model.model import TinyGPT


device = "cuda" if torch.cuda.is_available() else "cpu"

tokenizer = Tokenizer.from_file("src/tokenizer/tokenizer.json")

checkpoint = torch.load(
    "checkpoints/tiny_gpt_bpe.pt",
    map_location=device
)

cfg = checkpoint["config"]

model = TinyGPT(
    vocab_size=checkpoint["vocab_size"],
    block_size=cfg["block_size"],
    n_embd=cfg["n_embd"],
    n_head=cfg["n_head"],
    n_layer=cfg["n_layer"],
    dropout=cfg["dropout"]
).to(device)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

prompt = """Question: What is 2 + 2?
Reasoning:"""


input_ids = tokenizer.encode(prompt).ids

idx = torch.tensor(
    [input_ids],
    dtype=torch.long,
    device=device
)

output_ids = model.generate(
    idx,
    max_new_tokens=200,
    Temperature=0.3,
    min_p=0.1
)[0].tolist()

text = tokenizer.decode(output_ids)

print(text)