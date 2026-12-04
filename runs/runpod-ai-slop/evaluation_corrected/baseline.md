# Runpod AI reply fold-1 baseline; corrected F1

| metric | value |
|---|---:|
| n | 48 |
| positives | 12 |
| all-human accuracy | 0.7500 |
| all-human PR-AUC / AP | 0.2500 |
| all-human Brier | 0.2500 |
| Accuracy @0.5 | 0.2292 |
| Alerts @0.65 | 47 |
| Alert rate @0.65 | 0.9792 |
| Precision @0.65 | 0.2340 |
| Recall @0.65 | 0.9167 |
| F1 @0.65 | 0.3729 |
| Miss rate @0.65 | 0.0833 |
| FP / FN @0.65 | 36 / 1 |
| PR-AUC / AP | 0.1876 |
| ROC-AUC | 0.2454 |
| Brier | 0.7521 |
| ECE | 0.7493 |

## Per-fold

| fold | n | positives | alerts | precision | recall | miss rate | F1 | PR-AUC / AP | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 48 | 12 | 47 | 0.2340 | 0.9167 | 0.0833 | 0.3729 | 0.1876 | 0.7521 |

## Cluster bootstrap

| metric | 95% interval |
|---|---:|
| f1 | [0.0714, 0.6842] |
| pr_auc | [0.0814, 0.5589] |
| roc_auc | [0.1659, 0.6226] |
| brier | [0.4648, 0.9450] |
| ece | [0.4750, 0.9536] |
