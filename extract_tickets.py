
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

OUTPUT.parent.mkdir(exist_ok=True)

reset()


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

Extract the following fields from the customer ticket:
subscriber_id, category, urgency, wants_refund.

Return only a valid JSON object.
Category must be one of:
billing, signal, plan_change, cancellation.

Urgency must be an integer from 1 to 5.
wants_refund must be true or false.
Use null when subscriber_id is not available.
"""


results = []
success_count = 0
retry_count = 0

with open(INPUT, "r", encoding="utf-8-sig", newline="") as file:
    reader = csv.DictReader(file)

    for row in reader:
        ticket = row.get("text", "").strip()

        if not ticket:
            continue

        messages_after_ticket = []

        try:
            for attempt in range(2):
                response = chat(
                    system_prompt,
                    ticket,
                    max_tokens=200,
                    extra_user_messages=messages_after_ticket
                )

                try:
                    extracted = TicketExtraction.model_validate_json(
                        response
                    )
                    success_count += 1
                    break

                except (ValidationError, ValueError, json.JSONDecodeError) as error:
                    if attempt == 0:
                        retry_count += 1
                        messages_after_ticket = [
                            "VALIDATION ERROR: " + str(error)
                            + ". Return a corrected valid JSON object."
                        ]
                    else:
                        extracted = None

            if extracted is not None:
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
print("Input tickets:", 150)
print("Successfully extracted:", len(results))
print("Successful first/retry validations:", success_count)
print("Validation retries:", retry_count)
print("Saved:", OUTPUT)
