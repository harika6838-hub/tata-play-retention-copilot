
import csv
import sqlite3
from pathlib import Path

RAW = Path("data/raw")
CLEAN = Path("data/clean")
CLEAN.mkdir(parents=True, exist_ok=True)

FILES = ["subscribers", "recharges", "plans"]

CITY_MAP = {
    "bombay": "Mumbai",
    "mumbai": "Mumbai",
    "madras": "Chennai",
    "chennai": "Chennai",
    "bangalore": "Bengaluru",
    "bengaluru": "Bengaluru",
    "hyd": "Hyderabad",
    "hyderabad": "Hyderabad",
    "calcutta": "Kolkata",
    "kolkata": "Kolkata",
    "pune": "Pune",
    "delhi": "Delhi",
    "new delhi": "Delhi"
}

def clean_value(column, value):
    value = value.strip()

    if not value:
        return ""

    if column == "city":
        return CITY_MAP.get(value.lower(), value.title())

    if column == "auto_renew":
        if value.lower() in ("yes", "y"):
            return "Yes"
        if value.lower() in ("no", "n"):
            return "No"

    if column == "closure_request_logged":
        if value.lower() in ("yes", "y"):
            return "Yes"
        if value.lower() in ("no", "n"):
            return "No"

    if column == "status":
        return value.capitalize()

    if column == "payment_mode":
        return value.title()

    return value


def clean_csv(filename):
    source = RAW / f"{filename}.csv"
    destination = CLEAN / f"{filename}.csv"

    with open(source, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        rows = list(reader)

    original_count = len(rows)

    # Remove exact duplicate records
    unique_rows = []
    seen = set()

    for row in rows:
        key = tuple((field, row[field]) for field in fieldnames)

        if key not in seen:
            seen.add(key)
            unique_rows.append(row)

    # Standardize values without filling missing data
    for row in unique_rows:
        for column in fieldnames:
            row[column] = clean_value(column, row[column])

    with open(destination, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(unique_rows)

    print(f"{filename}:")
    print("  Original rows:", original_count)
    print("  Removed duplicates:", original_count - len(unique_rows))
    print("  Clean rows:", len(unique_rows))


def create_database():
    db_path = Path("data/tataplay.db")

    if db_path.exists():
        db_path.unlink()

    connection = sqlite3.connect(db_path)
    cursor = connection.cursor()

    for filename in FILES:
        csv_path = CLEAN / f"{filename}.csv"

        with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            columns = reader.fieldnames

            column_definitions = ", ".join(
                f'"{column}" TEXT' for column in columns
            )

            cursor.execute(
                f'CREATE TABLE "{filename}" ({column_definitions})'
            )

            placeholders = ", ".join("?" for _ in columns)
            column_names = ", ".join(f'"{c}"' for c in columns)

            insert_sql = (
                f'INSERT INTO "{filename}" '
                f'({column_names}) VALUES ({placeholders})'
            )

            batch = [
                tuple(row[column] if row[column] != "" else None
                      for column in columns)
                for row in reader
            ]

            cursor.executemany(insert_sql, batch)

    connection.commit()

    print("\nDatabase created:", db_path)

    for filename in FILES:
        cursor.execute(f'SELECT COUNT(*) FROM "{filename}"')
        print(f"{filename} table rows:", cursor.fetchone()[0])

    connection.close()


if __name__ == "__main__":
    print("Starting data cleaning...\n")

    for filename in FILES:
        clean_csv(filename)

    print("\nCreating SQLite database...")
    create_database()

    print("\nPart A cleaning completed.")
