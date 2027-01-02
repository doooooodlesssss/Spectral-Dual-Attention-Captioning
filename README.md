# Spectral dual-attention captioning

Does working in the frequency domain (FFT and DCT) help an image captioner? This repo trains the same captioner three ways, three times each, and compares them on 5,000 photos.

## Result

**Frequency methods did not help here, and DCT fusion made the captions worse.** A [follow-up](#follow-up-why-dct-fusion-hurts) shows that the loss comes from fusing on DCT coefficients, not from throwing detail away. Adding the FFT layer to the plain captioner made no clear difference. Fusing on DCT coefficients and keeping only the lowest 3 × 3 cost about 4 CIDEr points against both other versions, and all three seeds agree.

Scores are multiplied by 100, on 5,000 test photos: the mean of 3 training runs, ± their standard deviation.

| Version | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | METEOR | ROUGE-L | CIDEr | SPICE |
|---|---|---|---|---|---|---|---|---|
| plain | 67.5 ± 0.6 | 49.9 ± 0.7 | 36.1 ± 0.7 | 26.0 ± 0.6 | 23.6 ± 0.2 | 50.5 ± 0.4 | 84.2 ± 2.0 | 16.9 ± 0.2 |
| fft | 67.4 ± 0.5 | 49.9 ± 0.6 | 36.0 ± 0.6 | 25.9 ± 0.5 | 23.6 ± 0.2 | 50.5 ± 0.4 | 84.1 ± 1.6 | 16.9 ± 0.2 |
| full | 66.3 ± 0.3 | 48.5 ± 0.5 | 34.7 ± 0.4 | 24.8 ± 0.4 | 23.0 ± 0.2 | 49.6 ± 0.2 | 80.0 ± 0.7 | 16.1 ± 0.1 |

CIDEr changes, photo by photo:

| Comparison | Change | 95% range | Each seed | Verdict |
|---|---|---|---|---|
| fft against plain | -0.1 | -0.6 to +0.4 | +0.5, -0.5, -0.3 | no clear difference |
| full against plain | -4.2 | -5.0 to -3.4 | -3.1, -7.1, -2.4 | worse |
| full against fft | -4.1 | -4.9 to -3.3 | -3.6, -6.6, -2.1 | worse |

Both tables are copied from [`results/RESULTS.md`](results/RESULTS.md), which a script writes from the saved runs in [`results/`](results). The runs came from [this GitHub job](https://github.com/doooooodlesssss/Spectral-Dual-Attention-Captioning/actions/runs/52139244433).

### Follow-up: why DCT fusion hurts

The `full` version changes two things at once: it fuses on DCT coefficients, and it throws away all but the lowest ones. The follow-up trains it again keeping 5, 7 and all 10 frequencies each way, to tell the two apart.

**Fusing on DCT coefficients is what hurts.** Keeping every frequency is about as much worse than no DCT as keeping 3 of 10. How much detail is kept makes no clear difference.

| DCT frequencies kept each way | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | METEOR | ROUGE-L | CIDEr | SPICE |
|---|---|---|---|---|---|---|---|---|
| fft (no DCT) | 67.4 ± 0.5 | 49.9 ± 0.6 | 36.0 ± 0.6 | 25.9 ± 0.5 | 23.6 ± 0.2 | 50.5 ± 0.4 | 84.1 ± 1.6 | 16.9 ± 0.2 |
| 3 of 10 | 66.3 ± 0.3 | 48.5 ± 0.5 | 34.7 ± 0.4 | 24.8 ± 0.4 | 23.0 ± 0.2 | 49.6 ± 0.2 | 80.0 ± 0.7 | 16.1 ± 0.1 |
| 5 of 10 | 66.2 ± 0.2 | 48.4 ± 0.2 | 34.8 ± 0.2 | 24.9 ± 0.2 | 23.1 ± 0.2 | 49.7 ± 0.2 | 80.1 ± 0.5 | 16.2 ± 0.2 |
| 7 of 10 | 66.1 ± 0.1 | 48.3 ± 0.0 | 34.7 ± 0.1 | 24.8 ± 0.1 | 23.0 ± 0.1 | 49.5 ± 0.1 | 79.7 ± 0.5 | 16.3 ± 0.1 |
| 10 of 10 | 66.4 ± 0.2 | 48.6 ± 0.3 | 34.8 ± 0.1 | 24.9 ± 0.0 | 23.0 ± 0.2 | 49.7 ± 0.2 | 80.0 ± 0.7 | 16.2 ± 0.1 |

| Question | Comparison | Change | 95% range | Each seed | Verdict |
|---|---|---|---|---|---|
| Fusing on DCT coefficients, with nothing discarded | 10 of 10 against fft (no DCT) | -4.1 | -4.8 to -3.3 | -3.5, -5.2, -3.4 | worse |
| Discarding all but 3 of 10 | 3 of 10 against 10 of 10 | -0.0 | -0.7 to +0.6 | -0.1, -1.4, +1.3 | no clear difference |
| Discarding all but 5 of 10 | 5 of 10 against 10 of 10 | +0.0 | -0.6 to +0.6 | +0.6, -0.6, +0.1 | no clear difference |
| Discarding all but 7 of 10 | 7 of 10 against 10 of 10 | -0.3 | -0.9 to +0.2 | -0.4, -0.5, -0.0 | no clear difference |

This was planned after the first study's test scores were known, and uses the same test photos. The comparisons and the rule were fixed in the code before any follow-up run was scored. Both tables are copied from [`results/FOLLOWUP.md`](results/FOLLOWUP.md), and the runs came from [this GitHub job](https://github.com/doooooodlesssss/Spectral-Dual-Attention-Captioning/actions/runs/52299716664).

**Demo:** https://doooooodlesssss.github.io/Spectral-Dual-Attention-Captioning/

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
for s in 0 1 2; do for k in 0.5 0.7 1.0; do python -m captioning.train --version full --seed $s --keep $k; done; done   # follow-up
python -m captioning.followup
cp results/followup.json docs/followup.json
cp results/summary.json docs/results.json          # the demo page reads this copy
python -m captioning.demo                          # captions for the demo page
```

On GitHub, changing `.github/run-study` and pushing on any branch except `main` does the main study on ten free machines, and `.github/run-followup` does the follow-up. Training saves after every pass and continues where it stopped.

## Limits

- 12,000 training photos is about a tenth of what captioners usually train on, so scores are well below modern ones. The point is the comparison.
- Three seeds show large effects, not small ones.
- The 95% ranges cover the choice of test photos, not the choice of training photos.
- The follow-up reuses the test photos of the main study, and its ranges aren't adjusted for making several comparisons.
- An earlier description of this project included a LLaVA step that rewrote captions. It isn't part of this study.

## Credit

By [Diya Bangera](https://www.diyabangera.in/).

This started from [abdelhadie-almalla/image_captioning](https://github.com/abdelhadie-almalla/image_captioning), an Xception + YOLOv4 captioner with attention. The current code is a rewrite in PyTorch. The notebooks and scripts from the first version are in `archive/`; they are kept for history and aren't used.
