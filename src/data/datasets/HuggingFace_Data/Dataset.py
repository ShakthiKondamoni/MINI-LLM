from datasets import load_dataset

print("Downloading Wikipedia...")

dataset = load_dataset(
    "wikimedia/wikipedia",
    "20231101.en",
    split="train"
)

print("Saving dataset...")

dataset.save_to_disk(
    "src/data/raw/wikipedia"
)

print("Done!")