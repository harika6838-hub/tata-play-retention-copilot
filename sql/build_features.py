
import csv
from pathlib import Path
from datetime import datetime

CLEAN = Path("data/clean")
CUTOFF = datetime.strptime("2026-03-31", "%Y-%m-%d")

recharge_stats = {}

# --------------------------------------------------
# 1. Read recharge data and calculate recharge features
# --------------------------------------------------

with open(
    CLEAN / "recharges.csv",
    "r",
    encoding="utf-8-sig",
    newline=""
) as f:

    reader = csv.DictReader(f)

    for row in reader:

        date = datetime.strptime(
            row["recharge_date"].strip(),
            "%Y-%m-%d"
        )

        # Ignore recharge records after cutoff date
        if date > CUTOFF:
            continue

        sid = row["subscriber_id"].strip()

        stats = recharge_stats.setdefault(sid, {
            "recharge_count": 0,
            "success_count": 0,
            "failed_count": 0,
            "pending_count": 0,
            "successful_amount": 0.0,
            "last_success_date": None
        })

        stats["recharge_count"] += 1

        status = row["status"].strip().lower()

        if status == "success":

            stats["success_count"] += 1

            # Clean amount values such as INR 848, ₹848, 1,200
            amount_text = row["amount_inr"].strip()

            amount_text = (
                amount_text
                .upper()
                .replace("INR", "")
                .replace("₹", "")
                .replace(",", "")
                .strip()
            )

            amount = float(amount_text)

            stats["successful_amount"] += amount

            if (
                stats["last_success_date"] is None
                or date > stats["last_success_date"]
            ):
                stats["last_success_date"] = date

        elif status == "failed":

            stats["failed_count"] += 1

        elif status == "pending":

            stats["pending_count"] += 1


# --------------------------------------------------
# 2. Read subscriber data
# --------------------------------------------------

with open(
    CLEAN / "subscribers.csv",
    "r",
    encoding="utf-8-sig",
    newline=""
) as f:

    subscribers = list(csv.DictReader(f))


# --------------------------------------------------
# 3. Combine subscriber and recharge features
# --------------------------------------------------

output_rows = []

for sub in subscribers:

    sid = sub["subscriber_id"].strip()

    stats = recharge_stats.get(sid, {
        "recharge_count": 0,
        "success_count": 0,
        "failed_count": 0,
        "pending_count": 0,
        "successful_amount": 0.0,
        "last_success_date": None
    })

    last_date = stats["last_success_date"]

    if last_date is not None:
        days_since = (CUTOFF - last_date).days
    else:
        days_since = ""

    output_rows.append({

        "subscriber_id": sid,
        "city": sub["city"],
        "plan_id": sub["plan_id"],
        "tenure_months": sub["tenure_months"],
        "age": sub["age"],
        "payment_mode": sub["payment_mode"],
        "auto_renew": sub["auto_renew"],
        "add_on_count": sub["add_on_count"],
        "monthly_recharge_inr": sub["monthly_recharge_inr"],
        "hours_watched_per_week": sub["hours_watched_per_week"],
        "hd_hours_per_week": sub["hd_hours_per_week"],
        "sports_hours_per_week": sub["sports_hours_per_week"],
        "channels_watched": sub["channels_watched"],
        "support_calls_90d": sub["support_calls_90d"],

        "recharge_count": stats["recharge_count"],
        "success_count": stats["success_count"],
        "failed_count": stats["failed_count"],
        "pending_count": stats["pending_count"],

        "successful_amount": round(
            stats["successful_amount"], 2
        ),

        "days_since_last_success": days_since,

        "churned": sub["churned"]

    })


# --------------------------------------------------
# 4. Save engineered features
# --------------------------------------------------

output_file = CLEAN / "model_features.csv"

if output_rows:

    with open(
        output_file,
        "w",
        encoding="utf-8",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(output_rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(output_rows)

else:
    raise ValueError("No subscriber records found.")


# --------------------------------------------------
# 5. Display completion details
# --------------------------------------------------

print("\nFeature engineering completed successfully!")
print("Subscribers:", len(output_rows))
print("Features:", len(output_rows[0]) - 2)
print("Output file:", output_file)
print("Cutoff date: 2026-03-31")
