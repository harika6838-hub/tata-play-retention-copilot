
import csv
import re
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent
POLICY_DIR = ROOT / "data" / "policies"
TICKET_FILE = ROOT / "data" / "raw" / "tickets.csv"
OUTPUT = ROOT / "outputs" / "rag_eval.csv"

OUTPUT.parent.mkdir(exist_ok=True)


def tokenize(text):
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def load_policy_chunks():
    chunks = []

    for path in sorted(POLICY_DIR.glob("*.txt")):
        content = path.read_text(encoding="utf-8")

        paragraphs = [
            p.strip()
            for p in re.split(r"\n\s*\n", content)
            if p.strip()
        ]

        for index, paragraph in enumerate(paragraphs):
            chunks.append({
                "policy_file": path.name,
                "chunk_id": f"{path.stem}_{index + 1}",
                "text": paragraph,
                "tokens": tokenize(paragraph)
            })

    return chunks


def retrieve(question, chunks, top_k=3):
    query_tokens = tokenize(question)

    ranked = []

    for chunk in chunks:
        overlap = query_tokens & chunk["tokens"]

        score = len(overlap) / max(len(query_tokens), 1)

        ranked.append((score, chunk))

    ranked.sort(key=lambda item: item[0], reverse=True)

    return [
        (score, chunk)
        for score, chunk in ranked[:top_k]
        if score > 0
    ]


chunks = load_policy_chunks()

if not chunks:
    raise RuntimeError("No policy text files or chunks found.")

results = []

with open(TICKET_FILE, "r", encoding="utf-8-sig", newline="") as file:
    reader = csv.DictReader(file)

    for row in reader:
        question = row.get("text", "").strip()

        matches = retrieve(question, chunks)

        if matches:
            best_score, best_chunk = matches[0]
            retrieved_file = best_chunk["policy_file"]
            retrieved_chunk = best_chunk["chunk_id"]
            retrieved_text = best_chunk["text"]
        else:
            best_score = 0
            retrieved_file = ""
            retrieved_chunk = ""
            retrieved_text = ""

        results.append({
            "ticket_id": row.get("ticket_id", ""),
            "ticket_text": question,
            "true_category": row.get("true_category", ""),
            "retrieved_policy": retrieved_file,
            "retrieved_chunk": retrieved_chunk,
            "retrieval_score": round(best_score, 4),
            "retrieved_text": retrieved_text
        })


fields = [
    "ticket_id",
    "ticket_text",
    "true_category",
    "retrieved_policy",
    "retrieved_chunk",
    "retrieval_score",
    "retrieved_text"
]

with open(OUTPUT, "w", encoding="utf-8", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=fields)
    writer.writeheader()
    writer.writerows(results)


print("\nRAG RETRIEVAL COMPLETED")
print("-----------------------")
print("Policy chunks:", len(chunks))
print("Tickets evaluated:", len(results))
print("Tickets with a match:", sum(
    1 for row in results if row["retrieved_policy"]
))
print("Policy distribution:", dict(Counter(
    row["retrieved_policy"]
    for row in results
    if row["retrieved_policy"]
)))
print("Saved:", OUTPUT)
