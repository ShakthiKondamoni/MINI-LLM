import json
from .base_reader import BaseReader
from .jsonl_reader import TEXT_KEYS


class JsonReader(BaseReader):
    def read(self):
        try:
            with open(self.path, "r", encoding="utf-8", errors="ignore") as f:
                data = json.load(f)
        except Exception:
            return

        if isinstance(data, dict):
            data = [data]

        if not isinstance(data, list):
            return

        for obj in data:
            parts = []

            for key in TEXT_KEYS:
                if isinstance(obj, dict) and key in obj and obj[key]:
                    parts.append(str(obj[key]))

            text = "\n".join(parts)

            if text.strip():
                yield {
                    "text": text,
                    "source": str(self.path),
                }