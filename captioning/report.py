"""Build results/RESULTS.md from the nine saved runs. Nothing is typed by hand.

python -m captioning.report
"""
import argparse
import json
from pathlib import Path

import numpy as np

from . import config as C
from .score import METRICS

PAIRS = (("fft", "plain"), ("full", "plain"), ("full", "fft"))


def load_runs(folder, images):
    runs = {}
    for v in C.VERSIONS:
        for s in C.SEEDS:
            path = Path(folder) / f"{v}_seed{s}"
            run = json.loads((path / "scores.json").read_text())
            photo = json.loads((path / "cider_per_photo.json").read_text())
            if (run["version"], run["seed"], run["random_keep"]) != (v, s, False):
                raise RuntimeError(f"{path} holds a different run")
            if run["images"] != images or len(photo) != images:
                raise RuntimeError(f"{path} covers {run['images']} photos, not {images}")
            run["photo"] = np.array([photo[k] for k in sorted(photo, key=int)])
            run["ids"] = sorted(photo, key=int)
            runs[v, s] = run
    if len({tuple(r["ids"]) for r in runs.values()}) != 1:
        raise RuntimeError("the runs were scored on different photos")
    return runs


def compare(runs, new, old) -> dict:
    """Photo-by-photo CIDEr change, averaged over seeds, with a 95% bootstrap range."""
    by_seed = np.stack([runs[new, s]["photo"] - runs[old, s]["photo"] for s in C.SEEDS])
    change = by_seed.mean(0)
    rng = np.random.default_rng(C.BOOTSTRAP_SEED)
    means = np.array([change[rng.integers(0, len(change), len(change))].mean()
                      for _ in range(C.BOOTSTRAP_SAMPLES)])
    low, high = np.percentile(means, [2.5, 97.5])
    seeds = by_seed.mean(1)
    if low > 0 and (seeds > 0).all():
        verdict = "better"
    elif high < 0 and (seeds < 0).all():
        verdict = "worse"
    else:
        verdict = "no clear difference"
    return {"new": new, "old": old, "change": float(change.mean()), "low": float(low),
            "high": float(high), "seeds": seeds.tolist(), "verdict": verdict}


def build(runs, images) -> tuple[str, dict]:
    table = {v: {m: [runs[v, s]["scores"][m] for s in C.SEEDS] for m in METRICS}
             for v in C.VERSIONS}
    pairs = [compare(runs, a, b) for a, b in PAIRS]
    lines = ["# Results", "",
             "Written by `python -m captioning.report`. Don't edit by hand.", "",
             f"Scores are multiplied by 100, on {images:,} test photos: the mean of "
             f"{len(C.SEEDS)} training runs, ± their standard deviation.", "",
             "| Version | " + " | ".join(METRICS) + " |", "|---" * (len(METRICS) + 1) + "|"]
    for v in C.VERSIONS:
        cells = [f"{100 * np.mean(x):.1f} ± {100 * np.std(x, ddof=1):.1f}" for x in table[v].values()]
        lines.append(f"| {v} | " + " | ".join(cells) + " |")
    lines += ["", "## CIDEr changes, photo by photo", "",
              "| Comparison | Change | 95% range | Each seed | Verdict |", "|---|---|---|---|---|"]
    for c in pairs:
        seeds = ", ".join(f"{100 * x:+.1f}" for x in c["seeds"])
        lines.append(f"| {c['new']} against {c['old']} | {100 * c['change']:+.1f} | "
                     f"{100 * c['low']:+.1f} to {100 * c['high']:+.1f} | {seeds} | {c['verdict']} |")
    lines += ["", "“Better” means the whole range is above zero and every seed agrees; "
              "“worse” is the reverse. The range covers the choice of test photos, not "
              "the choice of training photos.", "", "## Runs", "",
              "| Run | Best pass | CIDEr |", "|---|---|---|"]
    lines += [f"| {v}_seed{s} | {r['best_pass']} of {r['epochs']} | {100 * r['scores']['CIDEr']:.1f} |"
              for (v, s), r in runs.items()]
    return "\n".join(lines) + "\n", {"images": images, "scores": table, "comparisons": pairs}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    p.add_argument("--images", type=int, default=C.SIZES["test"])
    args = p.parse_args()
    text, summary = build(load_runs(args.results, args.images), args.images)
    (Path(args.results) / "RESULTS.md").write_text(text)
    (Path(args.results) / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(text)


if __name__ == "__main__":
    main()
