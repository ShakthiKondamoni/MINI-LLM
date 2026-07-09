import torch
from tokenizers import Tokenizer

class BPEDataset:
        def __init__(self,text_path,tokenizer_path,block_size):
            self.tokenizer = Tokenizer.from_file(tokenizer_path)
            self.block_size = block_size

            with open(text_path , 'r',encoding = 'utf-8') as f:
                text = f.read()

            ids = self.tokenizer.encode(text).ids
            self.data = torch.tensor(ids, dtype=torch.long)


        def get_vocab_size(self):
            return self.tokenizer.get_vocab_size()

        def encode(self,text):
            return self.tokenizer.encode(text).ids

        def decode(self,ids):
            return self.tokenizer.decode(ids)

        def get_batch(self, data, batch_size, device):
            ix = torch.randint(len(data) - self.block_size, (batch_size,))

            x = torch.stack([
                data[i:i + self.block_size]
                for i in ix
            ])

            y = torch.stack([
                data[i + 1:i + self.block_size + 1]
                for i in ix
            ])

            return x.to(device), y.to(device)        