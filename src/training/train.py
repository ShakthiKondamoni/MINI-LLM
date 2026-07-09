import os
import sys
import torch
from tokenizers import Tokenizer

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.configs import tiny_gpt as config
from src.data.datasets.memmap_dataset import MemMapDataset
from src.model.model import TinyGPT


device = "cuda" if torch.cuda.is_available() else "cpu"

tokenizer = Tokenizer.from_file("src/tokenizer/tokenizer.json")
vocab_size = tokenizer.get_vocab_size()

dataset = MemMapDataset(
    train_bin="src/data/processed/train.bin",
    val_bin="src/data/processed/validation.bin",
    block_size=config.block_size,
    vocab_size=vocab_size,
)


def get_batch(split):
    return dataset.get_batch(
        split=split,
        batch_size=config.batch_size,
        device=device,
    )


@torch.no_grad()
def estimate_loss(model):
    out = {}
    model.eval()

    for split in ["train", "val"]:
        losses = torch.zeros(config.eval_iters)

        for k in range(config.eval_iters):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()

        out[split] = losses.mean().item()

    model.train()
    return out


model = TinyGPT(
    vocab_size=vocab_size,
    block_size=config.block_size,
    n_embd=config.n_embd,
    n_head=config.n_head,
    n_layer=config.n_layer,
    dropout=config.dropout,
).to(device)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=config.learning_rate,
)

print(f"Device: {device}")
print(f"Vocab size: {vocab_size}")
print(f"Train tokens: {len(dataset.train_data):,}")
print(f"Val tokens: {len(dataset.val_data):,}")
print(f"Parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")


for step in range(config.max_iters):
    if step % config.eval_interval == 0:
        losses = estimate_loss(model)

        print(
            f"step {step}: "
            f"train loss {losses['train']:.4f}, "
            f"val loss {losses['val']:.4f}"
        )

    xb, yb = get_batch("train")

    logits, loss = model(xb, yb)

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()


os.makedirs("checkpoints", exist_ok=True)

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "vocab_size": vocab_size,
        "config": {
            "block_size": config.block_size,
            "n_embd": config.n_embd,
            "n_head": config.n_head,
            "n_layer": config.n_layer,
            "dropout": config.dropout,
        },
    },
    "checkpoints/tiny_gpt_bpe.pt",
)

print("Saved model to checkpoints/tiny_gpt_bpe.pt")