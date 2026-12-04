# Verdict-MQ ai_slop fold 3

| metric | value |
|---|---:|
| n | 47 |
| positives | 12 |
| all-human accuracy | 0.7447 |
| all-human PR-AUC / AP | 0.2553 |
| all-human Brier | 0.2553 |
| Accuracy @0.5 | 0.7660 |
| Alerts @0.65 | 2 |
| Alert rate @0.65 | 0.0426 |
| Precision @0.65 | 1.0000 |
| Recall @0.65 | 0.1667 |
| F1 @0.65 | 0.2857 |
| Miss rate @0.65 | 0.8333 |
| FP / FN @0.65 | 0 / 10 |
| PR-AUC / AP | 0.6090 |
| ROC-AUC | 0.8095 |
| Brier | 0.1507 |
| ECE | 0.1856 |

## Per-fold

| fold | n | positives | alerts | precision | recall | miss rate | F1 | PR-AUC / AP | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 | 47 | 12 | 2 | 1.0000 | 0.1667 | 0.8333 | 0.2857 | 0.6090 | 0.1507 |

## Cluster bootstrap

| metric | 95% interval |
|---|---:|
| f1 | [0.2500, 0.4800] |
| pr_auc | [0.3155, 0.7365] |
| roc_auc | [0.5253, 0.8791] |
| brier | [0.0918, 0.4698] |
| ece | [0.1192, 0.6804] |
