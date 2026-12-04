# Laya multilingual RLCD ai_slop fold 1

| metric | value |
|---|---:|
| n | 48 |
| positives | 12 |
| all-human accuracy | 0.7500 |
| all-human PR-AUC / AP | 0.2500 |
| all-human Brier | 0.2500 |
| Accuracy @0.5 | 0.5000 |
| Alerts @0.65 | 14 |
| Alert rate @0.65 | 0.2917 |
| Precision @0.65 | 0.1429 |
| Recall @0.65 | 0.1667 |
| F1 @0.65 | 0.1538 |
| Miss rate @0.65 | 0.8333 |
| FP / FN @0.65 | 12 / 10 |
| PR-AUC / AP | 0.2363 |
| ROC-AUC | 0.4479 |
| Brier | 0.3518 |
| ECE | 0.3678 |

## Per-fold

| fold | n | positives | alerts | precision | recall | miss rate | F1 | PR-AUC / AP | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 48 | 12 | 14 | 0.1429 | 0.1667 | 0.8333 | 0.1538 | 0.2363 | 0.3518 |

## Cluster bootstrap

| metric | 95% interval |
|---|---:|
| f1 | [0.0526, 0.3668] |
| pr_auc | [0.1407, 0.6152] |
| roc_auc | [0.3682, 0.8176] |
| brier | [0.2420, 0.4894] |
| ece | [0.2932, 0.4896] |
