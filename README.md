# Spectral dual-attention captioning

Does working in the frequency domain (FFT and DCT) help an image captioner? This repo trains the same captioner three ways, three times each, and compares them on 5,000 photos.

**Results: training in progress.** They will appear in `results/RESULTS.md`, written by a script from the saved runs.

## The model

1. **Scene.** Xception (frozen, ImageNet weights) turns a 299 × 299 photo into a 10 × 10 grid of 2,048 numbers. PCA, fitted on training photos only, cuts each cell to 256.
2. **Objects.** YOLOv4 (frozen, COCO weights) finds up to 10 objects. Each has a position, size, confidence and class.
3. **Dual attention.** At each word, one Bahdanau attention weighs the 100 grid cells and another weighs the objects.
4. **Shared grid.** Each object is painted onto the grid cells its box touches.
5. **Fusion.** scene + scene × object. The full version does this on DCT coefficients and keeps the lowest 3 × 3 of 10 × 10.
6. **FFT layer.** A 2D FFT across the grid, one learned complex weight per frequency and channel, then the inverse FFT.
7. **Pooling.** A second attention turns the grid into one vector.
8. **Decoder.** A GRU with 512 units writes the caption, with beam search of width 3.

| Version | Dual attention | FFT layer | DCT fusion | What it tests |
|---|---|---|---|---|
| `plain` | Yes | No | No | The starting point |
| `fft` | Yes | Yes | No | Does the FFT layer help? |
| `full` | Yes | Yes | Yes | Does DCT fusion add anything? |

For a given seed, all versions see the same photos and captions in the same order, and their shared layers start from the same weights. Every setting is in [`captioning/config.py`](captioning/config.py), and the design claims above are checked in [`tests/`](tests/test_kit.py).

## Data

COCO 2014 with the Karpathy split: 12,000 training, 1,000 validation and 5,000 test photos, chosen with a fixed seed. The test set is all 5,000 Karpathy test photos and is scored once per run. The pass with the best validation CIDEr is used.

## Run it

You need Python 3.13 and Java 11. No GPU, account or login is needed.

```bash
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python -m pytest -q
```

A quick trial on 400 photos (its scores mean nothing):

```bash
python -m captioning.data --tiny --out tiny
python -m captioning.extract --data tiny --out tiny_features --fit-pca
python -m captioning.extract --data tiny --out tiny_features
python -m captioning.train --version full --seed 0 --data tiny --features tiny_features --out tiny_results --epochs 30
```

The whole study:

```bash
python -m captioning.data
python -m captioning.extract --fit-pca
for i in 0 1 2 3 4 5 6 7 8 9; do python -m captioning.extract --shard $i --shards 10; done
for s in 0 1 2; do for v in plain fft full; do python -m captioning.train --version $v --seed $s; done; done
python -m captioning.train --version full --seed 0 --random-keep   # model for the demo
python -m captioning.report
```

On GitHub, changing `.github/run-study` and pushing does the same thing on ten free machines. Training saves after every pass and continues where it stopped.

## Limits

- 12,000 training photos is about a tenth of what captioners usually train on, so scores are well below modern ones. The point is the comparison.
- Three seeds show large effects, not small ones.
- The 95% ranges cover the choice of test photos, not the choice of training photos.
- An earlier description of this project included a LLaVA step that rewrote captions. It isn't part of this study.

## Credit

This started from [abdelhadie-almalla/image_captioning](https://github.com/abdelhadie-almalla/image_captioning), an Xception + YOLOv4 captioner with attention. The current code is a rewrite in PyTorch. The notebooks and scripts from the first version are in `archive/`; they are kept for history and aren't used.
