import pyarrow.parquet as pq
from .base_reader import BaseReader


TEXT_KEYS = [
    "text", "content", "body", "article",
    "question", "answer", "problem", "solution",
    "prompt", "response", "instruction", "output",
    "code", "docstring", "func_code_string",
    "func_documentation_string"
]


class ParquetReader(BaseReader):
    def __init__(self, path, batch_size=1000):
        super().__init__(path)
        self.batch_size = batch_size

    def read(self):
        try:
            parquet_file = pq.ParquetFile(self.path)
        except Exception as e:
            print(f"[WARN] Cannot open parquet {self.path}: {e}")
            return

        columns = [
            col for col in TEXT_KEYS
            if col in parquet_file.schema.names
        ]

        if not columns:
            print(f"[WARN] No text columns in {self.path}")
            return

        for batch in parquet_file.iter_batches(
            batch_size=self.batch_size,
            columns=columns
        ):
            table = batch.to_pydict()
            rows = len(next(iter(table.values())))

            for i in range(rows):
                parts = []

                for col in columns:
                    value = table[col][i]
                    if value is not None:
                        parts.append(str(value))

                text = "\n".join(parts)

                if text.strip():
                    yield {
                        "text": text,
                        "source": str(self.path),
                    }