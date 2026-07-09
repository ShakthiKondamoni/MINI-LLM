import json
from .base_reader import BaseReader


TEXT_KEYS = [
    "text", "content", "question", "answer",
    "problem", "solution", "prompt", "response",
    "instruction", "output", "code"
]


class JsonlReader(BaseReader):
    def read(self):
        with open(self.path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue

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