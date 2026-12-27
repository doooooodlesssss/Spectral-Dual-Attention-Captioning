# Results

Written by `python -m captioning.report`. Don't edit by hand.

Scores are multiplied by 100, on 5,000 test photos: the mean of 3 training runs, ± their standard deviation.

| Version | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | METEOR | ROUGE-L | CIDEr | SPICE |
|---|---|---|---|---|---|---|---|---|
| plain | 67.5 ± 0.6 | 49.9 ± 0.7 | 36.1 ± 0.7 | 26.0 ± 0.6 | 23.6 ± 0.2 | 50.5 ± 0.4 | 84.2 ± 2.0 | 16.9 ± 0.2 |
| fft | 67.4 ± 0.5 | 49.9 ± 0.6 | 36.0 ± 0.6 | 25.9 ± 0.5 | 23.6 ± 0.2 | 50.5 ± 0.4 | 84.1 ± 1.6 | 16.9 ± 0.2 |
| full | 66.3 ± 0.3 | 48.5 ± 0.5 | 34.7 ± 0.4 | 24.8 ± 0.4 | 23.0 ± 0.2 | 49.6 ± 0.2 | 80.0 ± 0.7 | 16.1 ± 0.1 |

## CIDEr changes, photo by photo

| Comparison | Change | 95% range | Each seed | Verdict |
|---|---|---|---|---|
| fft against plain | -0.1 | -0.6 to +0.4 | +0.5, -0.5, -0.3 | no clear difference |
| full against plain | -4.2 | -5.0 to -3.4 | -3.1, -7.1, -2.4 | worse |
| full against fft | -4.1 | -4.9 to -3.3 | -3.6, -6.6, -2.1 | worse |

“Better” means the whole range is above zero and every seed agrees; “worse” is the reverse. The range covers the choice of test photos, not the choice of training photos.

## Runs

| Run | Best pass | CIDEr |
|---|---|---|
| plain_seed0 | 15 of 20 | 83.0 |
| plain_seed1 | 19 of 20 | 86.5 |
| plain_seed2 | 20 of 20 | 83.2 |
| fft_seed0 | 17 of 20 | 83.5 |
| fft_seed1 | 20 of 20 | 86.0 |
| fft_seed2 | 16 of 20 | 82.9 |
| full_seed0 | 18 of 20 | 79.9 |
| full_seed1 | 13 of 20 | 79.4 |
| full_seed2 | 17 of 20 | 80.8 |
