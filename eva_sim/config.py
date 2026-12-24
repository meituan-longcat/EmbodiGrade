"""Read plain YAML and the compressed benchmark configuration."""

import gzip
from pathlib import Path


def config_path(plain: Path) -> Path:
    compressed = plain.with_suffix(plain.suffix + ".gz")
    return compressed if not plain.exists() and compressed.is_file() else plain


def read_config(path: Path) -> str:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            return stream.read()
    return path.read_text(encoding="utf-8")
