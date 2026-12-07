
import csv
import json
from pathlib import Path
from datetime import date
from llm_client import chat

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs"

PRIORITY_FILE = OUTPUT_DIR / "retention_priority.csv"
SEGMENTS_FILE = OUTPUT_DIR / "segments.csv"
RECHARGES_FILE = ROOT / "data" / "raw" / "recharges.csv"
POLICY_FILE = ROOT / "data" / "policies" / "retention_offers_policy.txt"
OUTPUT_FILE = OUTPUT_DIR / "retention_briefs.jsonl"

CUTOFF_DATE = date(2026, 3, 31)
SIX_MONTHS_START = date(2025, 10, 1)


def read_csv(path):
    with open(path, "r", encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def count_failed_recharges():
    counts = {}

    for row in read_csv(RECHARGES_FILE):
        try:
            recharge_date = date.fromisoformat(row["recharge_date"])
        except (ValueError, KeyError):
            continue

        status = row["status"].strip().lower()

        if (
            SIX_MONTHS_START <= recharge_date <= CUTOFF_DATE
            and status in {"failed", "failure"}
        ):
            subscriber_id = row["subscriber_id"]
            counts[subscriber_id] = counts.get(subscriber_id, 0) + 1

    return counts


def main():
    priorities = read_csv(PRIORITY_FILE)
    segments = read_csv(SEGMENTS_FILE)
    failed_counts = count_failed_recharges()

    segment_lookup = {
        row["subscriber_id"]: row
        for row in segments
    }

    policy_text = POLICY_FILE.read_text(encoding="utf-8")

    system_prompt = """
You are a RETENTION BRIEF assistant.

Generate a brief using only the supplied subscriber facts and policy context.
Do not invent subscriber details or policy rules.
Return valid JSON only.
"""

    results = []

    for subscriber in priorities:
        subscriber_id = subscriber["subscriber_id"]
        segment = segment_lookup.get(subscriber_id)

        if not segment:
            continue

        risk_band = subscriber["priority_tier"]
        tenure = int(float(segment["tenure_months"]))
        failed = failed_counts.get(subscriber_id, 0)

        user_prompt = f"""
subscriber_id: {subscriber_id}
risk_band: {risk_band}
tenure_months: {tenure}
failed_recharges_6m: {failed}

POLICY CONTEXT:
[retention_offers_policy.txt]
{policy_text}
"""

        try:
            response = chat(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                max_tokens=250,
                retries=5
            )

            brief = json.loads(response)

            if brief.get("subscriber_id") != subscriber_id:
                raise ValueError("Subscriber ID mismatch")

            if brief.get("risk_band") != risk_band:
                raise ValueError("Risk band mismatch")

            if not brief.get("recommended_action"):
                raise ValueError("Missing recommended action")

            if risk_band == "High" and brief.get("policy_source") != "retention_offers_policy.txt":
                raise ValueError("High-risk offer has no supporting policy")

            brief["tenure_months"] = tenure
            brief["failed_recharges_6m"] = failed
            brief["churn_probability"] = float(subscriber["churn_probability"])
            brief["expected_revenue_at_risk"] = float(
                subscriber["expected_revenue_at_risk"]
            )
            brief["segment_name"] = segment["segment_name"]

            results.append(brief)

        except Exception as error:
            print(f"Skipped {subscriber_id}: {error}")

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        for result in results:
            file.write(json.dumps(result) + "\n")

    print("\nRETENTION COPILOT COMPLETED")
    print("---------------------------")
    print("Priority subscribers:", len(priorities))
    print("Generated briefs:", len(results))
    print("Skipped briefs:", len(priorities) - len(results))
    print("Saved:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
