"""Train one version with one seed, then caption and score the test photos once.

python -m captioning.train --version full --seed 0
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import config as C
from . import data as D
from .model import PAD, Captioner
from .score import cider, score_run, tokenize

KEEP_CHOICES = [k / 10 for k in range(1, 11)]


def load_features(folder):
    parts = [np.load(f) for f in sorted(Path(folder).glob("shard_*_of_*.npz"))]
    if not parts:
        raise RuntimeError(f"no feature files in {folder}")
    ids = np.concatenate([p["ids"] for p in parts])
    if len(set(ids.tolist())) != len(ids):
        raise RuntimeError("the same photo appears twice in the feature files")
    scene = torch.from_numpy(np.concatenate([p["scene"] for p in parts]))
    objects = torch.from_numpy(np.concatenate([p["objects"] for p in parts]))
    return {int(i): n for n, i in enumerate(ids)}, scene, objects


def epoch_plan(n_captions: list[int], seed: int, epoch: int):
    """Photo order and caption choice. Depends on the seed and pass, not the version."""
    rng = np.random.default_rng([seed, epoch])
    order = rng.permutation(len(n_captions))
    return order, (rng.random(len(n_captions)) * np.array(n_captions)).astype(int)


def learning_rate(step, total):
    return C.LEARNING_RATE * 0.5 * (1 + math.cos(math.pi * step / total))


def pad(rows):
    out = torch.zeros(len(rows), max(map(len, rows)), dtype=torch.long)
    for i, r in enumerate(rows):
        out[i, :len(r)] = torch.tensor(r)
    return out


def make_captions(model, rows, where, scene, objects, vocab, batch=100):
    out = {}
    for i in range(0, len(rows), batch):
        part = rows[i:i + batch]
        at = [where[r["id"]] for r in part]
        for r, seq in zip(part, model.caption(scene[at].float(), objects[at])):
            out[r["id"]] = " ".join(vocab[w] for w in seq)
    return out


def save(obj, path):
    part = Path(f"{path}.part")
    torch.save(obj, part)
    part.replace(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--version", choices=C.VERSIONS, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--data", default="data")
    p.add_argument("--features", default="features")
    p.add_argument("--out", default="results")
    p.add_argument("--epochs", type=int, default=C.EPOCHS)
    p.add_argument("--random-keep", action="store_true",
                   help="demo model: a random DCT keep ratio for each batch")
    p.add_argument("--keep", type=float, default=C.KEEP_RATIO,
                   help="follow-up study: DCT keep ratio of the full version")
    p.add_argument("--max-minutes", type=float, default=float("inf"),
                   help="stop after a pass once this long has gone by; run again to continue")
    args = p.parse_args()
    if args.random_keep and args.version != "full":
        p.error("--random-keep needs --version full")
    changed = args.keep != C.KEEP_RATIO
    if changed and (args.version != "full" or args.random_keep):
        p.error("--keep needs --version full and no --random-keep")
    began = time.time()
    name = f"demo_seed{args.seed}" if args.random_keep else f"{args.version}_seed{args.seed}"
    if changed:
        name = f"full_keep{C.kept_frequencies(args.keep)}_seed{args.seed}"
    out = Path(args.out) / name
    out.mkdir(parents=True, exist_ok=True)
    if (out / "scores.json").exists():
        print(out, "already finished")
        return

    splits, vocab = D.load(args.data)
    index = {w: i for i, w in enumerate(vocab)}
    where, scene, objects = load_features(args.features)
    train = splits["train"]
    encoded = [[D.encode(c, index) for c in r["captions"]] for r in train]
    at = np.array([where[r["id"]] for r in train])
    n_captions = [len(e) for e in encoded]
    val_refs = tokenize({r["id"]: r["captions"] for r in splits["val"]})

    torch.manual_seed(args.seed)
    model = Captioner(len(vocab), args.version)
    optimizer = torch.optim.Adam(model.parameters(), lr=C.LEARNING_RATE)
    per_epoch = math.ceil(len(train) / C.BATCH_SIZE)
    total = args.epochs * per_epoch
    run = {"version": args.version, "seed": args.seed, "random_keep": args.random_keep,
           "epochs": args.epochs, "train_photos": len(train), "vocabulary": len(vocab)}
    if changed:
        run["keep_ratio"] = args.keep
    first, best, log = 0, -1.0, []
    if (out / "last.pt").exists():
        saved = torch.load(out / "last.pt", weights_only=False)
        if saved["run"] != run:
            raise RuntimeError(f"{out}/last.pt was made with other settings: {saved['run']}")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["rng"])
        first, best, log = saved["epoch"], saved["best"], saved["log"]
        print("continuing after pass", first)

    for epoch in range(first, args.epochs):
        model.train()
        start, losses = time.time(), []
        order, choice = epoch_plan(n_captions, args.seed, epoch)
        keep_rng = np.random.default_rng([args.seed, epoch, 7])
        for b in range(per_epoch):
            rows = order[b * C.BATCH_SIZE:(b + 1) * C.BATCH_SIZE]
            words = pad([encoded[i][choice[i]] for i in rows])
            model.keep = float(keep_rng.choice(KEEP_CHOICES)) if args.random_keep else args.keep
            for group in optimizer.param_groups:
                group["lr"] = learning_rate(epoch * per_epoch + b, total)
            logits = model(scene[at[rows]].float(), objects[at[rows]], words)
            loss = F.cross_entropy(logits.flatten(0, 1), words[:, 1:].flatten(), ignore_index=PAD)
            if not torch.isfinite(loss):
                raise RuntimeError("the loss is not a number; see README before changing settings")
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), C.CLIP_NORM)
            optimizer.step()
            losses.append(loss.item())
        speed = len(train) / (time.time() - start)
        model.keep = args.keep
        captions = make_captions(model, splits["val"], where, scene, objects, vocab)
        val, _ = cider(val_refs, tokenize({k: [v] for k, v in captions.items()}))
        log.append({"pass": epoch + 1, "loss": float(np.mean(losses)), "val_cider": val})
        print(f"pass {epoch + 1}: loss {np.mean(losses):.3f}  validation CIDEr {val:.4f}  "
              f"{speed:.0f} captions/s", flush=True)
        if val > best:
            best = val
            save({"model": model.state_dict(), "run": run, "epoch": epoch + 1}, out / "best.pt")
        save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
              "rng": torch.get_rng_state(), "epoch": epoch + 1, "best": best, "log": log,
              "run": run}, out / "last.pt")
        if epoch + 1 < args.epochs and (time.time() - began) / 60 > args.max_minutes:
            print("out of time; run the same command again to continue")
            sys.exit(3)

    (out / "log.json").write_text(json.dumps(log, indent=1) + "\n")
    chosen = torch.load(out / "best.pt", weights_only=False)
    model.load_state_dict(chosen["model"])
    model.keep = args.keep
    if not (out / "captions.json").exists():
        captions = make_captions(model, splits["test"], where, scene, objects, vocab)
        (out / "captions.json").write_text(json.dumps(captions, indent=0, sort_keys=True) + "\n")
    (out / "run.json").write_text(json.dumps({**run, "best_pass": chosen["epoch"]}, indent=2) + "\n")
    del scene, objects, optimizer
    print(json.dumps(score_run(out, args.data), indent=2))


if __name__ == "__main__":
    main()
