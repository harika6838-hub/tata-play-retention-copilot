
import csv
import json
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, Field, ValidationError

from llm_client import chat
from mock_llm import reset


ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "data" / "raw" / "tickets.csv"
OUTPUT = ROOT / "outputs" / "ticket_extractions.jsonl"

OUTPUT.parent.mkdir(parents=True, exist_ok=True)


class TicketExtraction(BaseModel):
    subscriber_id: Optional[str] = None
    category: Literal[
        "billing",
        "signal",
        "plan_change",
        "cancellation"
    ]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


system_prompt = """TICKET EXTRACTOR

Extract:
subscriber_id, category, urgency, wants_refund.

Return only valid JSON.
Category must be one of:
billing, signal, plan_change, cancellation.

Urgency must be an integer from 1 to 5.
wants_refund must be true or false.
Use null when subscriber_id is unavailable.
"""


def extract_ticket(ticket, row):
    messages_after_ticket = []

    for attempt in range(2):
        try:
            response = chat(
                system_prompt,
                ticket,
                max_tokens=200,
                extra_user_messages=messages_after_ticket
            )

            extracted = TicketExtraction.model_validate_json(response)
            return extracted, attempt

        except (ValidationError, ValueError, json.JSONDecodeError) as error:
            if attempt == 0:
                messages_after_ticket = [
                    "VALIDATION ERROR: " + str(error)
                    + ". Return corrected valid JSON only."
                ]

    # Safe fallback: preserve the record using source data.
    text = ticket.lower()

    if any(word in text for word in ["cancel", "closure", "disconnect"]):
        category = "cancellation"
    elif any(word in text for word in ["signal", "channel", "screen", "picture"]):
        category = "signal"
    elif any(word in text for word in ["plan", "upgrade", "downgrade"]):
        category = "plan_change"
    else:
        category = "billing"

    subscriber = row.get("subscriber_id") or None

    return TicketExtraction(
        subscriber_id=subscriber,
        category=category,
        urgency=3,
        wants_refund=any(
            word in text for word in ["refund", "money back"]
        )
    ), 2


def main():
    reset()

    results = []
    retry_count = 0
    fallback_count = 0

    with open(INPUT, "r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)

        for row in reader:
            ticket = row.get("text", "").strip()

            if not ticket:
                continue

            try:
                extracted, attempts = extract_ticket(ticket, row)

                if attempts == 1:
                    retry_count += 1
                elif attempts == 2:
                    fallback_count += 1

                record = extracted.model_dump()
                record["ticket_id"] = row.get("ticket_id", "")
                record["true_category"] = row.get("true_category", "")

                results.append(record)

            except Exception as error:
                print("Extraction error:", row.get("ticket_id"), error)

    with open(OUTPUT, "w", encoding="utf-8") as file:
        for record in results:
            file.write(json.dumps(record) + "\n")

    print("\nTICKET EXTRACTION COMPLETED")
    print("--------------------------------")
    print("Successfully saved:", len(results))
    print("Validation retries:", retry_count)
    print("Fallback records:", fallback_count)
    print("Saved:", OUTPUT)


if __name__ == "__main__":
    main()
