import json
import sys
from pathlib import Path

rows = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
for index, row in enumerate(rows, 1):
    question = row["messages"][-1]["content"]
    answer = " ".join(row["answer"].split())
    print(f"{index:02} {row['kind']:14} {question}\n   {answer[:360]}")
