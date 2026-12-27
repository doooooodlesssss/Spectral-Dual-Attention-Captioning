"""Write docs/demo.json and docs/photos/ from the demo model.

python -m captioning.demo

The 12 photos were picked by subject before any caption was made for them.
"""
import argparse
import json
from pathlib import Path

import torch

from . import config as C
from .data import load
from .model import END, START, Captioner
from .train import KEEP_CHOICES, load_features

DIGITS = "0123456789abcdefghijklmnopqrstuvwxyz"
WIDTHS = {"": 640, "small/": 160}


@torch.no_grad()
def looks(model, scene, objects, ids) -> torch.Tensor:
    """The second attention's weights at each word of one caption: (words, 100)."""
    model.eval()
    photo, state = model.encode(scene, objects)
    weights = []
    for word in [START, *ids][:len(ids)]:
        _, state, w = model.step(photo, state, torch.tensor([word]))
        weights.append(w[0])
    return torch.stack(weights) if weights else torch.zeros(0, C.GRID ** 2)


def pack(weights) -> list[str]:
    """One character a cell, 0 to z, scaled so the caption's largest weight is z."""
    top = weights.max() if weights.numel() else 1
    return ["".join(DIGITS[round(float(x / top) * 35)] for x in row) for row in weights]


def caption_all(model, scene, objects, vocab) -> list[dict]:
    out = []
    for keep in KEEP_CHOICES:
        model.keep = keep
        ids = model.caption(scene, objects)[0]
        out.append({"words": [vocab[i] for i in ids], "looks": pack(looks(model, scene, objects, ids))})
    return out


def save_photo(row, folder):
    import cv2
    from .extract import fetch_photo
    image = fetch_photo(row)
    h, w = image.shape[:2]
    for sub, width in WIDTHS.items():
        scale = min(1, width / max(h, w))
        path = Path(folder) / sub / f"{row['id']}.jpg"
        path.parent.mkdir(parents=True, exist_ok=True)
        small = cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(path), small, [cv2.IMWRITE_JPEG_QUALITY, 80, cv2.IMWRITE_JPEG_PROGRESSIVE, 1])
    return w, h


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--features", default="features")
    p.add_argument("--run", default="results/demo_seed0")
    p.add_argument("--out", default="docs")
    args = p.parse_args()
    splits, vocab = load(args.data)
    test = {r["id"]: r for r in splits["test"]}
    where, scene, objects = load_features(args.features)
    model = Captioner(len(vocab), "full")
    saved = torch.load(Path(args.run) / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(saved["model"] if "model" in saved else saved)
    photos = []
    for credit in json.loads(Path(__file__).with_name("demo_photos.json").read_text()):
        row, at = test[credit["id"]], where[credit["id"]]
        w, h = save_photo(row, Path(args.out) / "photos")
        photos.append({**credit, "width": w, "height": h, "people_wrote": row["captions"][0],
                       "settings": caption_all(model, scene[at:at + 1].float(), objects[at:at + 1], vocab)})
    out = Path(args.out) / "demo.json"
    out.write_text(json.dumps({"grid": C.GRID, "keep": KEEP_CHOICES, "photos": photos},
                              separators=(",", ":")) + "\n")
    for p in photos:
        print(p["id"], "|", p["people_wrote"])
        for k, s in zip(KEEP_CHOICES, p["settings"]):
            print("  ", k, " ".join(s["words"]))


if __name__ == "__main__":
    main()
