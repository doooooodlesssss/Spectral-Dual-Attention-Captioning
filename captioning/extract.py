"""Turn photos into frozen features: an Xception grid and YOLOv4 objects.

python -m captioning.extract --fit-pca            # once, on training photos only
python -m captioning.extract --shard 0 --shards 10
"""
import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "torch")

import numpy as np

from . import config as C
from .data import load
from .files import download, get

BATCH = 16


def fetch_photo(row) -> np.ndarray:
    import cv2
    raw = get(C.PHOTO_URL.format(folder=row["folder"], name=row["name"])).content
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"could not read photo {row['name']}")
    return image  # BGR


def photo_batches(rows):
    """Yields (rows, images), downloading the next batches in the background."""
    chunks = [rows[i:i + BATCH] for i in range(0, len(rows), BATCH)]
    with ThreadPoolExecutor(16) as pool:
        waiting = [(c, [pool.submit(fetch_photo, r) for r in c]) for c in chunks[:3]]
        for i in range(len(chunks)):
            chunk, jobs = waiting.pop(0)
            if i + 3 < len(chunks):
                c = chunks[i + 3]
                waiting.append((c, [pool.submit(fetch_photo, r) for r in c]))
            yield chunk, [j.result() for j in jobs]


class Xception:
    def __init__(self):
        import keras
        self.net = keras.applications.Xception(
            include_top=False, weights="imagenet",
            input_shape=(C.XCEPTION_SIZE, C.XCEPTION_SIZE, 3))

    def __call__(self, images) -> np.ndarray:
        import cv2
        import torch
        size = (C.XCEPTION_SIZE, C.XCEPTION_SIZE)
        x = np.stack([cv2.cvtColor(cv2.resize(i, size, interpolation=cv2.INTER_AREA),
                                   cv2.COLOR_BGR2RGB) for i in images]).astype("float32")
        with torch.no_grad():
            y = self.net(x / 127.5 - 1, training=False)
        y = y.detach().cpu().numpy()
        assert y.shape[1:] == (C.GRID, C.GRID, C.XCEPTION_DIM), y.shape
        return y.reshape(len(images), C.GRID ** 2, C.XCEPTION_DIM)


def pick_objects(raw: np.ndarray) -> np.ndarray:
    """YOLO rows (cx, cy, w, h, objectness, 80 class scores) -> (10, 6), best first."""
    import cv2
    out = np.zeros((C.MAX_OBJECTS, C.OBJECT_DIM), "float32")
    classes = raw[:, 5:].argmax(1)
    conf = raw[np.arange(len(raw)), 5 + classes]
    ok = conf > C.YOLO_CONFIDENCE
    box, classes, conf = raw[ok, :4], classes[ok], conf[ok]
    if len(box):
        corner = np.concatenate([box[:, :2] - box[:, 2:] / 2, box[:, 2:]], 1)
        # scaled up because OpenCV treats boxes as pixels
        keep = cv2.dnn.NMSBoxesBatched((corner * 1000).tolist(), conf.tolist(),
                                       classes.tolist(), C.YOLO_CONFIDENCE, C.YOLO_NMS)
        keep = sorted(np.asarray(keep).flatten(), key=lambda i: -conf[i])[:C.MAX_OBJECTS]
        for row, i in enumerate(keep):
            out[row] = [*box[i], conf[i], classes[i]]
    return out


class YOLO:
    def __init__(self):
        import cv2
        cfg = download(C.YOLO_CFG_URL, C.CACHE / "yolov4.cfg", C.YOLO_CFG_SHA256)
        weights = download(C.YOLO_WEIGHTS_URL, C.CACHE / "yolov4.weights", C.YOLO_WEIGHTS_SHA256)
        self.net = cv2.dnn.readNetFromDarknet(str(cfg), str(weights))
        self.layers = self.net.getUnconnectedOutLayersNames()

    def __call__(self, images) -> np.ndarray:
        import cv2
        out = []
        for image in images:
            # squashed, not cropped, so boxes line up with the Xception grid
            blob = cv2.dnn.blobFromImage(image, 1 / 255, (C.YOLO_SIZE, C.YOLO_SIZE), swapRB=True)
            self.net.setInput(blob)
            out.append(pick_objects(np.concatenate(self.net.forward(self.layers))))
        return np.stack(out)


def fit_pca(blocks, dim=C.PCA_DIM) -> dict[str, np.ndarray]:
    """PCA from running sums, so all cells never sit in memory together."""
    n, total, outer = 0, 0, 0
    for x in blocks:
        x = x.reshape(-1, x.shape[-1]).astype("float64")
        n, total, outer = n + len(x), total + x.sum(0), outer + x.T @ x
    mean = total / n
    values, vectors = np.linalg.eigh(outer / n - np.outer(mean, mean))
    order = np.argsort(values)[::-1][:dim]
    vectors = vectors[:, order]
    vectors *= np.sign(vectors[np.abs(vectors).argmax(0), np.arange(dim)])
    return {"mean": mean.astype("float32"), "components": vectors.astype("float32"),
            "scale": np.float32(np.sqrt(values[order].mean())),
            "explained": np.float32(values[order].sum() / values.sum())}


def apply_pca(x, pca) -> np.ndarray:
    """One shared scale keeps the relative strength of the components."""
    return ((x - pca["mean"]) @ pca["components"] / pca["scale"]).astype("float16")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="features")
    p.add_argument("--fit-pca", action="store_true")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    args = p.parse_args()
    splits, _ = load(args.data)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pca_file = out / "pca.npz"

    if args.fit_pca:
        train = splits["train"]
        n = min(C.PCA_PHOTOS, len(train))
        pick = np.random.default_rng(C.SPLIT_SEED).choice(len(train), n, replace=False)
        net = Xception()
        pca = fit_pca(net(images) for _, images in photo_batches([train[i] for i in pick]))
        np.savez(pca_file, **pca)
        print(f"PCA from {n} training photos keeps {pca['explained']:.1%} of the variance")
        return

    done = out / f"shard_{args.shard:02d}_of_{args.shards:02d}.npz"
    if done.exists():
        print(done, "already finished")
        return
    pca = dict(np.load(pca_file))
    rows = [r for name in C.SIZES for r in splits[name]][args.shard::args.shards]
    xception, yolo = Xception(), YOLO()
    ids, scene, objects, start = [], [], [], time.time()
    for i, (chunk, images) in enumerate(photo_batches(rows)):
        ids += [r["id"] for r in chunk]
        scene.append(apply_pca(xception(images), pca))
        objects.append(yolo(images))
        if i % 10 == 0:
            print(f"{len(ids)}/{len(rows)}  {len(ids) / (time.time() - start):.1f} photos/s",
                  flush=True)
    part = done.with_suffix(".part.npz")
    np.savez(part, ids=np.array(ids), scene=np.concatenate(scene),
             objects=np.concatenate(objects))
    part.replace(done)
    print("saved", done)


if __name__ == "__main__":
    main()
