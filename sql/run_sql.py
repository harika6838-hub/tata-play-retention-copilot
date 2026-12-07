import sqlite3
from pathlib import Path

db_path = Path("data/tataplay.db")
sql_path = Path("sql/queries.sql")

connection = sqlite3.connect(db_path)
cursor = connection.cursor()

queries = sql_path.read_text(encoding="utf-8").split(";")

for query in queries:
    if query.strip():
        print("\n" + "=" * 50)
        print(query.strip())
        print("-" * 50)

        cursor.execute(query)
        for row in cursor.fetchall():
            print(row)

connection.close()