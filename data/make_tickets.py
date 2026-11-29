#!/usr/bin/env python3
"""Create a small synthetic ticket fixture in Verdict and Laya formats."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

ROUTE_ORDER = ["refund", "quality", "logistics"]

ROUTES = {
    "refund": {
        "criterion": "refunds, duplicate charges, or money-back requests",
        "templates": [
            "I was charged twice for order {order} and want a refund.",
            "Please return my money for order {order}; the charge is wrong.",
            "The customer cancelled order {order} and is asking for a refund.",
        ],
    },
    "quality": {
        "criterion": "damaged, broken, or defective items",
        "templates": [
            "The {item} arrived cracked and unusable.",
            "The {item} is defective; the product itself is broken.",
            "The customer says the {item} stopped working after one day.",
        ],
    },
    "logistics": {
        "criterion": "delivery, tracking, or shipping delays",
        "templates": [
            "The package for order {order} is late and tracking has not updated.",
            "My delivery is delayed; please check the shipment for order {order}.",
            "The courier marked order {order} as delivered, but it never arrived.",
        ],
    },
}

ITEMS = ["kettle", "headphones", "lamp", "battery pack", "coffee machine"]

SAFETY_CLAUSES = [
    "There is a burning smell and smoke coming from the device.",
    "The battery is swollen and hot to the touch.",
    "The item sparked when I plugged it in.",
    "A sharp broken edge cut the customer's hand.",
]

QUESTIONS = {
    "route": {
        "type": "choice",
        "instructions": "Which team should handle this ticket?",
        "criteria": {key: ROUTES[key]["criterion"] for key in ROUTE_ORDER},
    },
    "safety": {
        "type": "noul",
        "instructions": "Does the ticket report a safety risk?",
    },
}


def route_soft(label: str, rng: random.Random) -> list[float]:
    if rng.random() < 0.2:
        top = rng.uniform(0.52, 0.62)
    else:
        top = rng.uniform(0.72, 0.90)
    rest = 1.0 - top
    others = [key for key in ROUTE_ORDER if key != label]
    left = rest * rng.uniform(0.3, 0.7)
    values = {label: top, others[0]: left, others[1]: rest - left}
    return [values[key] for key in ROUTE_ORDER]


def safety_soft(label: bool, rng: random.Random) -> list[float]:
    if rng.random() < 0.2:
        p_true = rng.uniform(0.52, 0.62) if label else rng.uniform(0.38, 0.48)
    else:
        p_true = rng.uniform(0.72, 0.90) if label else rng.uniform(0.08, 0.25)
    return [1.0 - p_true, p_true]


def make_case(index: int, rng: random.Random) -> dict:
    route = rng.choice(ROUTE_ORDER)
    safety = rng.random() < 0.3
    order = f"ORD-{index:04d}"
    item = rng.choice(ITEMS)
    state = rng.choice(ROUTES[route]["templates"]).format(order=order, item=item)
    if order not in state:
        state += f" Order {order}."
    if safety:
        state += " " + rng.choice(SAFETY_CLAUSES)
    elif rng.random() < 0.3:
        state += " No one was hurt and there is no safety issue."

    return {
        "id": f"T-{index:04d}",
        "state": state,
        "route": route,
        "safety": safety,
        "route_probs": route_soft(route, rng),
        "safety_probs": safety_soft(safety, rng),
    }


def laya_row(case: dict, label_kind: str) -> dict:
    row = {"state": case["state"], "questions": QUESTIONS}
    if label_kind == "hard":
        row["expected"] = {"route": case["route"], "safety": case["safety"]}
    else:
        row["gold"] = {
            "route": {
                "probabilities": {
                    key: value
                    for key, value in zip(ROUTE_ORDER, case["route_probs"])
                }
            },
            "safety": {
                "probabilities": {
                    "false": case["safety_probs"][0],
                    "true": case["safety_probs"][1],
                }
            },
        }
    return row


def verdict_rows(case: dict, soft: bool) -> list[dict]:
    route_options = [
        f"{key}: {ROUTES[key]['criterion']}" for key in ROUTE_ORDER
    ]
    safety_options = [
        "false: no safety risk reported",
        "true: safety risk reported",
    ]
    route_meta = {"question_id": "route"}
    safety_meta = {"question_id": "safety"}
    if soft:
        route_meta["soft"] = case["route_probs"]
        safety_meta["soft"] = case["safety_probs"]

    return [
        {
            "text": case["state"],
            "question": f"{QUESTIONS['route']['instructions']}\n\nContext:\n{case['state']}",
            "options": route_options,
            "answer": ROUTE_ORDER.index(case["route"]),
            "qtype": "choice",
            "task": "ticket_route",
            "meta": route_meta,
        },
        {
            "text": case["state"],
            "question": f"{QUESTIONS['safety']['instructions']}\n\nContext:\n{case['state']}",
            "options": safety_options,
            "answer": 1 if case["safety"] else 0,
            "qtype": "noul",
            "task": "ticket_safety",
            "meta": safety_meta,
        },
    ]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/generated")
    parser.add_argument("--train", type=int, default=300)
    parser.add_argument("--val", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261129)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    cases = [make_case(i, rng) for i in range(args.train + args.val)]
    rng.shuffle(cases)
    train, val = cases[: args.train], cases[args.train :]

    out = Path(args.out)
    write_jsonl(
        out / "laya_train_hard.jsonl",
        [laya_row(case, "hard") for case in train],
    )
    write_jsonl(
        out / "laya_train_soft.jsonl",
        [laya_row(case, "soft") for case in train],
    )
    write_jsonl(
        out / "laya_val.jsonl",
        [
            {
                "state": case["state"],
                "questions": QUESTIONS,
                "expected": {"route": case["route"], "safety": case["safety"]},
                "gold": laya_row(case, "soft")["gold"],
            }
            for case in val
        ],
    )

    for mode, soft in (("hard", False), ("soft", True)):
        data_dir = out / f"verdict_{mode}"
        write_jsonl(
            data_dir / "ticket_demo_train.jsonl",
            [row for case in train for row in verdict_rows(case, soft=soft)],
        )
        write_jsonl(
            data_dir / "ticket_demo_val.jsonl",
            [row for case in val for row in verdict_rows(case, soft=True)],
        )

    print(
        f"wrote {len(train)} train / {len(val)} val cases "
        f"({len(train) * 2} / {len(val) * 2} decisions) to {out}"
    )


if __name__ == "__main__":
    main()
