# Verdict-MQ ai_slop fold 2

| metric | value |
|---|---:|
| n | 50 |
| positives | 12 |
| all-human accuracy | 0.7600 |
| all-human PR-AUC / AP | 0.2400 |
| all-human Brier | 0.2400 |
| Accuracy @0.5 | 0.8800 |
| Alerts @0.65 | 5 |
| Alert rate @0.65 | 0.1000 |
| Precision @0.65 | 1.0000 |
| Recall @0.65 | 0.4167 |
| F1 @0.65 | 0.5882 |
| Miss rate @0.65 | 0.5833 |
| FP / FN @0.65 | 0 / 7 |
| PR-AUC / AP | 0.8021 |
| ROC-AUC | 0.8838 |
| Brier | 0.1084 |
| ECE | 0.0914 |

## Per-fold

| fold | n | positives | alerts | precision | recall | miss rate | F1 | PR-AUC / AP | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 50 | 12 | 5 | 1.0000 | 0.4167 | 0.5833 | 0.5882 | 0.8021 | 0.1084 |

## Cluster bootstrap

| metric | 95% interval |
|---|---:|
| f1 | [0.3333, 0.8421] |
| pr_auc | [0.4789, 0.9628] |
| roc_auc | [0.7429, 0.9299] |
| brier | [0.0279, 0.3757] |
| ece | [0.0054, 0.4407] |
