# Follow-up: how much DCT detail matters

Written by `python -m captioning.followup`. Don't edit by hand.

This study was planned after the first study's test scores were known, on the same 5,000 test photos. Its comparisons and rule were fixed before its own runs were scored.

Every row has the FFT layer. Scores are multiplied by 100: the mean of 3 training runs, ± their standard deviation.

| DCT frequencies kept each way | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | METEOR | ROUGE-L | CIDEr | SPICE |
|---|---|---|---|---|---|---|---|---|
| fft (no DCT) | 67.4 ± 0.5 | 49.9 ± 0.6 | 36.0 ± 0.6 | 25.9 ± 0.5 | 23.6 ± 0.2 | 50.5 ± 0.4 | 84.1 ± 1.6 | 16.9 ± 0.2 |
| 3 of 10 | 66.3 ± 0.3 | 48.5 ± 0.5 | 34.7 ± 0.4 | 24.8 ± 0.4 | 23.0 ± 0.2 | 49.6 ± 0.2 | 80.0 ± 0.7 | 16.1 ± 0.1 |
| 5 of 10 | 66.2 ± 0.2 | 48.4 ± 0.2 | 34.8 ± 0.2 | 24.9 ± 0.2 | 23.1 ± 0.2 | 49.7 ± 0.2 | 80.1 ± 0.5 | 16.2 ± 0.2 |
| 7 of 10 | 66.1 ± 0.1 | 48.3 ± 0.0 | 34.7 ± 0.1 | 24.8 ± 0.1 | 23.0 ± 0.1 | 49.5 ± 0.1 | 79.7 ± 0.5 | 16.3 ± 0.1 |
| 10 of 10 | 66.4 ± 0.2 | 48.6 ± 0.3 | 34.8 ± 0.1 | 24.9 ± 0.0 | 23.0 ± 0.2 | 49.7 ± 0.2 | 80.0 ± 0.7 | 16.2 ± 0.1 |

## CIDEr changes, photo by photo

| Question | Comparison | Change | 95% range | Each seed | Verdict |
|---|---|---|---|---|---|
| Fusing on DCT coefficients, with nothing discarded | 10 of 10 against fft (no DCT) | -4.1 | -4.8 to -3.3 | -3.5, -5.2, -3.4 | worse |
| Discarding all but 3 of 10 | 3 of 10 against 10 of 10 | -0.0 | -0.7 to +0.6 | -0.1, -1.4, +1.3 | no clear difference |
| Discarding all but 5 of 10 | 5 of 10 against 10 of 10 | +0.0 | -0.6 to +0.6 | +0.6, -0.6, +0.1 | no clear difference |
| Discarding all but 7 of 10 | 7 of 10 against 10 of 10 | -0.3 | -0.9 to +0.2 | -0.4, -0.5, -0.0 | no clear difference |

“Better” means the whole range is above zero and every seed agrees; “worse” is the reverse. The ranges aren't adjusted for making four comparisons.
