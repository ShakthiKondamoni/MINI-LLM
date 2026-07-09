from .base_reader import BaseReader


class TxtReader(BaseReader):
    def read(self):
        with open(self.path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()

        if text.strip():
            yield {
                "text": text,
                "source": str(self.path),
            }