from pathlib import Path


class CorpusWriter:
    def __init__(self, output_path):
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.file = open(self.output_path, "w", encoding="utf-8")

    def write(self, text, category, source):
        self.file.write(f"### CATEGORY: {category.upper()}\n")
        self.file.write(f"### SOURCE: {source}\n")
        self.file.write(text)
        self.file.write("\n\n")

    def close(self):
        self.file.close()