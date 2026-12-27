"""Choose the photos and build the vocabulary.

python -m captioning.data [--tiny] [--out data]
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

from . import config as C
from .files import download

SPECIAL = ["<pad>", "<start>", "<end>", "<unk>"]
HF_SPLITS = {"train": "train", "val": "validation", "test": "test"}


def words(caption: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", caption.lower())


def choose(rows: list[dict], n: int) -> list[dict]:
    """n rows picked with the fixed seed; the order of the input doesn't matter."""
    rows = sorted(rows, key=lambda r: r["id"])
    pick = np.random.default_rng(C.SPLIT_SEED).choice(len(rows), n, replace=False)
    return [rows[i] for i in sorted(pick)]


def check_no_overlap(splits: dict[str, list[dict]]):
    seen = {}
    for name, rows in splits.items():
        for r in rows:
            if r["id"] in seen:
                raise RuntimeError(f"photo {r['id']} is in both {seen[r['id']]} and {name}")
            seen[r["id"]] = name


def build_vocab(train_rows: list[dict]) -> list[str]:
    counts = Counter(w for r in train_rows for c in r["captions"] for w in words(c))
    return SPECIAL + sorted(w for w, n in counts.items() if n >= C.MIN_WORD_COUNT)


def encode(caption: str, index: dict[str, int]) -> list[int]:
    ids = [index.get(w, 3) for w in words(caption)[:C.MAX_WORDS]]
    return [1] + ids + [2]


def load(folder) -> tuple[dict, list[str]]:
    folder = Path(folder)
    return (json.loads((folder / "photos.json").read_text()),
            json.loads((folder / "vocab.json").read_text()))


def main():
    import pyarrow.parquet as pq
    p = argparse.ArgumentParser()
    p.add_argument("--tiny", action="store_true", help="400 photos, for a quick trial")
    p.add_argument("--out", default="data")
    args = p.parse_args()
    splits = {}
    for name, n in (C.TINY_SIZES if args.tiny else C.SIZES).items():
        remote = C.HF_FILE.format(split=HF_SPLITS[name])
        path = download(f"https://huggingface.co/datasets/{C.HF_REPO}/resolve/"
                        f"{C.HF_REVISION}/{remote}", C.CACHE / "hf" / Path(remote).name)
        table = pq.read_table(path, columns=["cocoid", "filepath", "filename", "sentences"])
        rows = [{"id": r["cocoid"], "folder": r["filepath"], "name": r["filename"],
                 "captions": [s.strip() for s in r["sentences"]]} for r in table.to_pylist()]
        splits[name] = choose(rows, n)
    check_no_overlap(splits)
    vocab = build_vocab(splits["train"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "photos.json").write_text(json.dumps(splits))
    (out / "vocab.json").write_text(json.dumps(vocab))
    print({k: len(v) for k, v in splits.items()}, "vocabulary", len(vocab))


if __name__ == "__main__":
    main()
