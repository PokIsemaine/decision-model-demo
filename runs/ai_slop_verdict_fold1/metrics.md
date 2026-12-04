# Verdict-MQ ai_slop fold 1

| metric | value |
|---|---:|
| n | 48 |
| positives | 12 |
| all-human accuracy | 0.7500 |
| all-human PR-AUC / AP | 0.2500 |
| all-human Brier | 0.2500 |
| Accuracy @0.5 | 0.7500 |
| Alerts @0.65 | 0 |
| Alert rate @0.65 | 0.0000 |
| Precision @0.65 | n/a |
| Recall @0.65 | 0.0000 |
| F1 @0.65 | n/a |
| Miss rate @0.65 | 1.0000 |
| FP / FN @0.65 | 0 / 12 |
| PR-AUC / AP | 0.6277 |
| ROC-AUC | 0.8426 |
| Brier | 0.1679 |
| ECE | 0.2023 |

## Per-fold

| fold | n | positives | alerts | precision | recall | miss rate | F1 | PR-AUC / AP | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 48 | 12 | 0 | n/a | 0.0000 | 1.0000 | n/a | 0.6277 | 0.1679 |

## Cluster bootstrap

| metric | 95% interval |
|---|---:|
| f1 | [n/a, n/a] |
| pr_auc | [0.0712, 0.8521] |
| roc_auc | [0.4057, 0.9013] |
| brier | [0.1070, 0.2481] |
| ece | [0.1576, 0.2607] |
