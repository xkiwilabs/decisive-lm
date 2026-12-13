# Raters per item

From each processed file's human targets (`human.n_raters`), one count per source item (clip, object or photo; `lineage.source_id`), its largest over questions. Produced by:

```
uv run python scripts/rater_counts.py --data data/processed/koniq10k.jsonl data/processed/crema_d.jsonl data/processed/things_living.jsonl data/processed/cifar10h.jsonl data/processed/wiki_toxicity.jsonl --groups train+gold_test gold_test all --out results/rater_counts.md
```

## koniq10k

Items per split: gold_calib 801, gold_test 1,214, train 7,058, val 1,000.

| Items | n items | median raters | mean | min | max |
|---|---|---|---|---|---|
| gold_calib | 801 | 105 | 106.8 | 94 | 155 |
| gold_test | 1,214 | 106 | 107.0 | 94 | 156 |
| train | 7,058 | 106 | 107.1 | 93 | 157 |
| val | 1,000 | 105 | 107.0 | 94 | 154 |
| **train + gold_test** | 8,272 | 106 | 107.1 | 93 | 157 |
| **gold_test** | 1,214 | 106 | 107.0 | 94 | 156 |
| **all** | 10,073 | 106 | 107.0 | 93 | 157 |

## crema_d

Items per split: gold_calib 902, gold_test 1,476, train 4,408, val 656.

| Items | n items | median raters | mean | min | max |
|---|---|---|---|---|---|
| gold_calib | 902 | 10 | 9.8 | 7 | 11 |
| gold_test | 1,476 | 10 | 9.8 | 7 | 12 |
| train | 4,408 | 10 | 9.9 | 6 | 12 |
| val | 656 | 10 | 9.9 | 6 | 12 |
| **train + gold_test** | 5,884 | 10 | 9.8 | 6 | 12 |
| **gold_test** | 1,476 | 10 | 9.8 | 7 | 12 |
| **all** | 7,442 | 10 | 9.8 | 6 | 12 |

## things_living

Items per split: gold_calib 174, gold_test 356, train 1,128, val 187.

| Items | n items | median raters | mean | min | max |
|---|---|---|---|---|---|
| gold_calib | 174 | 37 | 37.1 | 33 | 40 |
| gold_test | 356 | 37 | 37.3 | 32 | 40 |
| train | 1,128 | 37.5 | 37.4 | 30 | 40 |
| val | 187 | 37 | 37.4 | 33 | 40 |
| **train + gold_test** | 1,484 | 37 | 37.3 | 30 | 40 |
| **gold_test** | 356 | 37 | 37.3 | 32 | 40 |
| **all** | 1,845 | 37 | 37.3 | 30 | 40 |

## cifar10h

Items per split: gold_calib 4,007, gold_test 5,993.

| Items | n items | median raters | mean | min | max |
|---|---|---|---|---|---|
| gold_calib | 4,007 | 51 | 51.1 | 47 | 61 |
| gold_test | 5,993 | 51 | 51.1 | 47 | 63 |
| **train + gold_test** | 5,993 | 51 | 51.1 | 47 | 63 |
| **gold_test** | 5,993 | 51 | 51.1 | 47 | 63 |
| **all** | 10,000 | 51 | 51.1 | 47 | 63 |

## wiki_toxicity

Items per split: gold_calib 1,940, gold_test 3,060.

| Items | n items | median raters | mean | min | max |
|---|---|---|---|---|---|
| gold_calib | 1,940 | 10 | 10.0 | 8 | 20 |
| gold_test | 3,060 | 10 | 10.0 | 8 | 20 |
| **train + gold_test** | 3,060 | 10 | 10.0 | 8 | 20 |
| **gold_test** | 3,060 | 10 | 10.0 | 8 | 20 |
| **all** | 5,000 | 10 | 10.0 | 8 | 20 |
