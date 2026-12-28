"""Build results/FOLLOWUP.md: how much DCT detail matters. Nothing is typed by hand.

python -m captioning.followup

These comparisons and the verdict rule were fixed before any follow-up run was scored.
The idea for the follow-up came after the first study's test scores were known.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from . import config as C
from .report import compare
from .score import METRICS

KEEPS = (C.KEEP_RATIO, *C.FOLLOWUP_KEEP)
SIDE = {f"keep{C.kept_frequencies(k)}": k for k in KEEPS}
QUESTIONS = (
    ("keep10", "fft", "Fusing on DCT coefficients, with nothing discarded"),
    ("keep3", "keep10", "Discarding all but 3 of 10"),
    ("keep5", "keep10", "Discarding all but 5 of 10"),
    ("keep7", "keep10", "Discarding all but 7 of 10"),
)


def load_runs(folder, images):
    runs = {}
    for name in ("fft", *SIDE):
        for s in C.SEEDS:
            run_name = {"fft": "fft", "keep3": "full"}.get(name, f"full_{name}")
            path = Path(folder) / f"{run_name}_seed{s}"
            run = json.loads((path / "scores.json").read_text())
            photo = json.loads((path / "cider_per_photo.json").read_text())
            version = "fft" if name == "fft" else "full"
            if (run["version"], run["seed"], run["random_keep"]) != (version, s, False):
                raise RuntimeError(f"{path} holds a different run")
            if name != "fft" and run.get("keep_ratio", C.KEEP_RATIO) != SIDE[name]:
                raise RuntimeError(f"{path} used another keep ratio")
            if run["images"] != images or len(photo) != images:
                raise RuntimeError(f"{path} covers {run['images']} photos, not {images}")
            run["ids"] = sorted(photo, key=int)
            run["photo"] = np.array([photo[k] for k in run["ids"]])
            runs[name, s] = run
    if len({tuple(r["ids"]) for r in runs.values()}) != 1:
        raise RuntimeError("the runs were scored on different photos")
    return runs


def label(name):
    return "fft (no DCT)" if name == "fft" else f"{name[4:]} of 10"


def build(runs, images) -> tuple[str, dict]:
    names = ("fft", *SIDE)
    table = {v: {m: [runs[v, s]["scores"][m] for s in C.SEEDS] for m in METRICS} for v in names}
    pairs = [{**compare(runs, a, b), "question": q} for a, b, q in QUESTIONS]
    lines = ["# Follow-up: how much DCT detail matters", "",
             "Written by `python -m captioning.followup`. Don't edit by hand.", "",
             "This study was planned after the first study's test scores were known, on the same "
             f"{images:,} test photos. Its comparisons and rule were fixed before its own runs were scored.",
             "", "Every row has the FFT layer. Scores are multiplied by 100: the mean of "
             f"{len(C.SEEDS)} training runs, ± their standard deviation.", "",
             "| DCT frequencies kept each way | " + " | ".join(METRICS) + " |", "|---" * (len(METRICS) + 1) + "|"]
    for v in names:
        cells = [f"{100 * np.mean(x):.1f} ± {100 * np.std(x, ddof=1):.1f}" for x in table[v].values()]
        lines.append(f"| {label(v)} | " + " | ".join(cells) + " |")
    lines += ["", "## CIDEr changes, photo by photo", "",
              "| Question | Comparison | Change | 95% range | Each seed | Verdict |", "|---|---|---|---|---|---|"]
    for c in pairs:
        seeds = ", ".join(f"{100 * x:+.1f}" for x in c["seeds"])
        lines.append(f"| {c['question']} | {label(c['new'])} against {label(c['old'])} | {100 * c['change']:+.1f} | "
                     f"{100 * c['low']:+.1f} to {100 * c['high']:+.1f} | {seeds} | {c['verdict']} |")
    lines += ["", "“Better” means the whole range is above zero and every seed agrees; “worse” is the "
              "reverse. The ranges aren't adjusted for making four comparisons."]
    return "\n".join(lines) + "\n", {"images": images, "scores": table, "comparisons": pairs}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    p.add_argument("--images", type=int, default=C.SIZES["test"])
    args = p.parse_args()
    text, summary = build(load_runs(args.results, args.images), args.images)
    (Path(args.results) / "FOLLOWUP.md").write_text(text)
    (Path(args.results) / "followup.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(text)


if __name__ == "__main__":
    main()
