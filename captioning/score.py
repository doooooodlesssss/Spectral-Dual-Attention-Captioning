"""The only place scores come from: the standard COCO caption metrics.

python -m captioning.score results/full_seed0   # score saved captions again
"""
import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from . import config as C
from .files import download

METRICS = ("BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "METEOR", "ROUGE-L", "CIDEr", "SPICE")
MAVEN = "https://repo1.maven.org/maven2/edu/stanford/nlp/stanford-corenlp/3.6.0/"
SPICE_FILES = {  # SHA-256, taken from files that matched Maven's own SHA-1s
    "stanford-corenlp-3.6.0.jar":
        "d341d5863276f55782c5ef73212222d6b3b48e02ae1951ab6de7618d28b12742",
    "stanford-corenlp-3.6.0-models.jar":
        "d285157bd7887ee3018094b5dbae092e49088b023361ccdb550ee1daf9b2c9bd",
}


def tokenize(captions: dict[int, list[str]]) -> dict[int, list[str]]:
    from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer
    return PTBTokenizer().tokenize({k: [{"caption": c.replace("\n", " ")} for c in v]
                                    for k, v in captions.items()})


def cider(refs_tok, hyps_tok) -> tuple[float, dict[int, float]]:
    """Corpus CIDEr and the CIDEr of each photo. Takes tokenized captions."""
    from pycocoevalcap.cider.cider import Cider
    ids = sorted(refs_tok)
    mean, each = Cider().compute_score({i: refs_tok[i] for i in ids},
                                       {i: hyps_tok[i] for i in ids})
    return float(mean), {i: float(s) for i, s in zip(ids, each)}


def fetch_spice() -> Path:
    """Put the two big parser files next to SPICE and return its folder."""
    import pycocoevalcap
    home = Path(list(pycocoevalcap.__path__)[0]) / "spice"
    for name, checksum in SPICE_FILES.items():
        saved = download(MAVEN + name, C.CACHE / "spice" / name, checksum)
        if not (home / "lib" / name).exists():
            shutil.copy(saved, home / "lib" / name)
    return home


def spice(refs_tok, hyps_tok) -> float:
    home = fetch_spice()
    ids = sorted(refs_tok)
    with tempfile.TemporaryDirectory() as tmp:
        source, target = Path(tmp) / "in.json", Path(tmp) / "out.json"
        source.write_text(json.dumps([
            {"image_id": i, "test": hyps_tok[i][0], "refs": refs_tok[i]} for i in ids]))
        subprocess.run(["java", f"-Xmx{os.environ.get('SPICE_MEMORY', '8G')}", "-jar",
                        "spice-1.0.jar", str(source), "-out", str(target), "-silent"],
                       cwd=home, check=True)
        rows = json.loads(target.read_text())
    if len(rows) != len(ids):
        raise RuntimeError(f"SPICE scored {len(rows)} of {len(ids)} photos")
    return mean_spice([r["scores"]["All"]["f"] for r in rows])


def mean_spice(values) -> float:
    """Mean F-score. A photo SPICE can't score counts as zero, and is reported.

    pycocoevalcap would return "not a number" for the whole set in that case;
    otherwise the two give the same answer.
    """
    fixed = [float(v) if v is not None and np.isfinite(float(v)) else None for v in values]
    if missing := fixed.count(None):
        print(f"SPICE could not score {missing} of {len(fixed)} photos; counted as 0")
    return float(np.mean([v or 0.0 for v in fixed]))


def score_all(refs: dict[int, list[str]], hyps: dict[int, str]):
    """All eight scores as plain fractions, and the CIDEr of each photo."""
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.meteor.meteor import Meteor
    from pycocoevalcap.rouge.rouge import Rouge
    if set(refs) != set(hyps):
        raise ValueError("captions and references cover different photos")
    r, h = tokenize(refs), tokenize({k: [v] for k, v in hyps.items()})
    bleu, _ = Bleu(4).compute_score(r, h, verbose=0)
    scores = {f"BLEU-{i + 1}": float(b) for i, b in enumerate(bleu)}
    scores["METEOR"] = float(Meteor().compute_score(r, h)[0])
    scores["ROUGE-L"] = float(Rouge().compute_score(r, h)[0])
    scores["CIDEr"], per_photo = cider(r, h)
    scores["SPICE"] = spice(r, h)
    assert tuple(scores) == METRICS
    return scores, per_photo


def score_run(folder, data="data") -> dict:
    """Score folder/captions.json and write scores.json and cider_per_photo.json."""
    from .data import load
    folder = Path(folder)
    hyps = {int(k): v for k, v in json.loads((folder / "captions.json").read_text()).items()}
    refs = {r["id"]: r["captions"] for r in load(data)[0]["test"]}
    scores, per_photo = score_all(refs, hyps)
    info = json.loads((folder / "run.json").read_text())
    (folder / "cider_per_photo.json").write_text(json.dumps(per_photo, sort_keys=True))
    (folder / "scores.json").write_text(json.dumps(
        {**info, "images": len(hyps), "scores": scores}, indent=2) + "\n")
    return scores


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder")
    p.add_argument("--data", default="data")
    a = p.parse_args()
    print(json.dumps(score_run(a.folder, a.data), indent=2))
