# Verdict-MQ ai_slop five-fold OOF

| metric | value |
|---|---:|
| n | 239 |
| positives | 62 |
| all-human accuracy | 0.7406 |
| all-human PR-AUC / AP | 0.2594 |
| all-human Brier | 0.2594 |
| Accuracy @0.5 | 0.8159 |
| Alerts @0.65 | 25 |
| Alert rate @0.65 | 0.1046 |
| Precision @0.65 | 0.8800 |
| Recall @0.65 | 0.3548 |
| F1 @0.65 | 0.5057 |
| Miss rate @0.65 | 0.6452 |
| FP / FN @0.65 | 3 / 40 |
| PR-AUC / AP | 0.6909 |
| ROC-AUC | 0.8030 |
| Brier | 0.1379 |
| ECE | 0.0877 |

## Per-fold

| fold | n | positives | alerts | precision | recall | miss rate | F1 | PR-AUC / AP | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 48 | 12 | 0 | n/a | 0.0000 | 1.0000 | n/a | 0.6277 | 0.1679 |
| 2 | 50 | 12 | 5 | 1.0000 | 0.4167 | 0.5833 | 0.5882 | 0.8021 | 0.1084 |
| 3 | 47 | 12 | 2 | 1.0000 | 0.1667 | 0.8333 | 0.2857 | 0.6090 | 0.1507 |
| 4 | 46 | 15 | 16 | 0.8125 | 0.8667 | 0.1333 | 0.8387 | 0.9143 | 0.1056 |
| 5 | 48 | 11 | 2 | 1.0000 | 0.1818 | 0.8182 | 0.3077 | 0.5476 | 0.1569 |

## Cluster bootstrap

| metric | 95% interval |
|---|---:|
| f1 | [0.1577, 0.6970] |
| pr_auc | [0.4579, 0.8248] |
| roc_auc | [0.6777, 0.8714] |
| brier | [0.1001, 0.1860] |
| ece | [0.0553, 0.1648] |
