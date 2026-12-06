# Next round: collect and label more rows

The fold-1 comparison cannot separate the two objectives: 172 gradient rows,
19 calibration rows and 48 evaluation rows are too few to estimate a
temperature, and one account supplies every row. This is the collection plan
for the next round, not a result.

## Targets

| split | current | next round |
| --- | ---: | ---: |
| gradient training | 172 | 1000–2000 |
| temperature calibration | 19 | about 200, held out |
| final evaluation | 48 | 300+, never used for selection |

Keep the positive rate close to what the filter sees online. Rebalancing to
50/50 changes the prior the model learns and the meaning of its probability.

## What to collect

The extension reads the reply page's DOM and extracts six fields
(`post_text`, `author.name`, `author.handle`, `author.blue_verified`,
`reply_text`, `has_media`); it never calls an X endpoint. The frozen fold-1
export lost `has_media` and thread context, so collect both again:

- `has_media`, because an image changes what "AI slop" looks like.
- Thread context (`use_thread_context`), because the shipped extension scores
  a reply against the whole thread, not just its parent post.
- Account and time window, so the sampling rule can be audited later.

## Sampling

Stratify by account, topic and week instead of taking whatever the timeline
shows. Record the included accounts, date range and per-post reply counts
before labeling. A single account with 23 posts contributed every fold-1 row;
that is the main source of style bias, not the loss function.

## Labeling

`labeler/server.py` serves the local labeling page. It writes
`dataset/labels.json` and `dataset/labeled.jsonl`, and the model suggestion
endpoint can pre-fill a label. Keep the human decision:

- `1` keeps the reply as AI, `2` keeps it as human, `3` discards it.
- Do not accept suggestions without reading the reply; otherwise the teacher's
  bias becomes the training target.
- Double-label a sample and record disagreement. A label that two annotators
  cannot agree on is not a hard target.
- Keep `human_is_ai` binary. The upstream three-way `category` still has no
  human labels, so it cannot train a three-class head.

## Splitting and selection

Group by post *and* author. Fold-1 held out posts but let nine authors appear
on both sides; the next split should remove both overlaps.

- Calibration rows never receive gradient updates.
- Select the threshold on calibration rows with explicit false-positive and
  false-negative costs, then freeze it.
- Evaluate the final rows once. Do not choose the threshold, temperature or
  epoch on them.

## Objective comparison

Run at least three seeds and five folds with the same number of applied
optimizer updates. The fold-1 runs differ by six updates because AMP skipped
non-finite gradients; a fair comparison has to remove that difference or
report it per seed.
