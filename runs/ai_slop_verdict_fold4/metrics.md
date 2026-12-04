# Verdict-MQ ai_slop fold 4

| metric | value |
|---|---:|
| n | 46 |
| positives | 15 |
| all-human accuracy | 0.6739 |
| all-human PR-AUC / AP | 0.3261 |
| all-human Brier | 0.3261 |
| Accuracy @0.5 | 0.8913 |
| Alerts @0.65 | 16 |
| Alert rate @0.65 | 0.3478 |
| Precision @0.65 | 0.8125 |
| Recall @0.65 | 0.8667 |
| F1 @0.65 | 0.8387 |
| Miss rate @0.65 | 0.1333 |
| FP / FN @0.65 | 3 / 2 |
| PR-AUC / AP | 0.9143 |
| ROC-AUC | 0.9355 |
| Brier | 0.1056 |
| ECE | 0.1289 |

## Per-fold

| fold | n | positives | alerts | precision | recall | miss rate | F1 | PR-AUC / AP | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 46 | 15 | 16 | 0.8125 | 0.8667 | 0.1333 | 0.8387 | 0.9143 | 0.1056 |

## Cluster bootstrap

| metric | 95% interval |
|---|---:|
| f1 | [0.8387, 0.8387] |
| pr_auc | [0.8887, 0.9517] |
| roc_auc | [0.9092, 0.9422] |
| brier | [0.0058, 0.1595] |
| ece | [0.0488, 0.1614] |
