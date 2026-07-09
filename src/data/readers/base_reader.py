from pathlib import Path


class BaseReader:
    def __init__(self,path:Path):
        self.path = path

    def read(self):
        raise NotImplementedError("Subclasses must implement the read method.")