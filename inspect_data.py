
import csv
from pathlib import Path
from collections import Counter

files = [
    "subscribers.csv",
    "recharges.csv",
    "plans.csv",
    "tickets.csv",
    "few_shot_examples.csv",
    "policy_eval.csv"
]

for filename in files:
    path = Path("data/raw") / filename

    print("\n" + "=" * 60)
    print("FILE:", filename)

    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    print("Total rows:", len(rows))

    if not rows:
        continue

    print("Duplicate rows:", len(rows) - len({
        tuple(sorted(row.items())) for row in rows
    }))

    print("Missing values:")
    for column in rows[0]:
        missing = sum(
            1 for row in rows
            if not row[column].strip()
        )
        if missing:
            print(f"  {column}: {missing}")

    for column in ("city", "payment_mode", "auto_renew",
                   "closure_request_logged", "status",
                   "channel", "true_category", "plan_id"):
        if column in rows[0]:
            values = Counter(row[column].strip() for row in rows)
            print(f"\n{column}:", dict(values))
