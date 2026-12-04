# Runpod AI reply fold-1 full; corrected F1

| metric | value |
|---|---:|
| n | 48 |
| positives | 12 |
| all-human accuracy | 0.7500 |
| all-human PR-AUC / AP | 0.2500 |
| all-human Brier | 0.2500 |
| Accuracy @0.5 | 0.6042 |
| Alerts @0.65 | 7 |
| Alert rate @0.65 | 0.1458 |
| Precision @0.65 | 0.0000 |
| Recall @0.65 | 0.0000 |
| F1 @0.65 | 0.0000 |
| Miss rate @0.65 | 1.0000 |
| FP / FN @0.65 | 7 / 12 |
| PR-AUC / AP | 0.2724 |
| ROC-AUC | 0.5579 |
| Brier | 0.2906 |
| ECE | 0.3214 |

## Per-fold

| fold | n | positives | alerts | precision | recall | miss rate | F1 | PR-AUC / AP | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 48 | 12 | 7 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.2724 | 0.2906 |

## Cluster bootstrap

| metric | 95% interval |
|---|---:|
| f1 | [0.0000, 0.0000] |
| pr_auc | [0.0620, 0.7702] |
| roc_auc | [0.3125, 0.8056] |
| brier | [0.1193, 0.4489] |
| ece | [0.1157, 0.5005] |
