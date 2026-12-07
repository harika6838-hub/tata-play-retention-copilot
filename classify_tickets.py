
import csv
from pathlib import Path
from collections import Counter
from llm_client import chat
from mock_llm import reset

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "data" / "raw" / "tickets.csv"
OUTPUT = ROOT / "outputs" / "ticket_classification.csv"

OUTPUT.parent.mkdir(exist_ok=True)

reset()

# Few-shot examples must be inside the system prompt.
system_prompt = """TICKET CLASSIFIER

Classify each customer ticket into exactly one category:
billing, signal, plan_change, cancellation.

Return only the label.

Examples:

Ticket: I was charged twice for recharge.
Label: billing

Ticket: My TV screen is freezing and signal is weak.
Label: signal

Ticket: I want to upgrade my plan.
Label: plan_change

Ticket: Please cancel my subscription.
Label: cancellation
"""

allowed = {
    "billing",
    "signal",
    "plan_change",
    "cancellation"
}

results = []

with open(INPUT, "r", encoding="utf-8-sig", newline="") as file:
    reader = csv.DictReader(file)

    for row in reader:
        ticket = row.get("text", "").strip()

        if not ticket:
            continue

        prompt = "Ticket: " + ticket

        try:
            label = chat(
                system_prompt,
                prompt,
                max_tokens=80
            ).strip().lower()

            if label not in allowed:
                label = "billing"

        except Exception as error:
            print("Classification error:", error)
            label = "billing"

        results.append({
            "ticket_id": row.get("ticket_id", ""),
            "subscriber_id": row.get("subscriber_id", ""),
            "ticket_text": ticket,
            "true_category": row.get("true_category", ""),
            "predicted_category": label
        })

# Save predictions
fields = [
    "ticket_id",
    "subscriber_id",
    "ticket_text",
    "true_category",
    "predicted_category"
]

with open(OUTPUT, "w", encoding="utf-8", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=fields)
    writer.writeheader()
    writer.writerows(results)

# Calculate accuracy
correct = sum(
    row["true_category"] == row["predicted_category"]
    for row in results
)

accuracy = correct / len(results) if results else 0

print("\nTICKET CLASSIFICATION COMPLETED")
print("--------------------------------")
print("Total tickets:", len(results))
print("Category counts:", dict(Counter(
    row["predicted_category"] for row in results
)))
print("Correct predictions:", correct)
print("Accuracy:", round(accuracy * 100, 2), "%")
print("Output file:", OUTPUT)
