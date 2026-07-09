import numpy as np
import torch


class MemMapDataset:
    def __init__(self, train_bin, val_bin, block_size, vocab_size):
        self.block_size = block_size
        self.vocab_size = vocab_size

        dtype = np.uint16 if vocab_size <= 65535 else np.uint32

        self.train_data = np.memmap(train_bin, dtype=dtype, mode="r")
        self.val_data = np.memmap(val_bin, dtype=dtype, mode="r")

    def get_batch(self, split, batch_size, device):
        data = self.train_data if split == "train" else self.val_data

        ix = torch.randint(
            low=0,
            high=len(data) - self.block_size - 1,
            size=(batch_size,)
        )

        x = torch.stack([
            torch.from_numpy(
                data[i:i + self.block_size].astype(np.int64)
            )
            for i in ix
        ])

        y = torch.stack([
            torch.from_numpy(
                data[i + 1:i + self.block_size + 1].astype(np.int64)
            )
            for i in ix
        ])

        return x.to(device), y.to(device)