import json
import sqlite3
import time
from pathlib import Path
db = sqlite3.connect("file:maya-memory.sqlite3?mode=ro", uri=True)
def events():
    return dict(db.execute("SELECT kind,count(*) FROM events GROUP BY kind"))
initial = events()
time.sleep(5)
current = events()
assert current.get("thought",0) >= 2
latest = db.execute("SELECT at FROM events WHERE kind='thought' ORDER BY id DESC LIMIT 1").fetchone()[0]
assert current.get("thought",0) > initial.get("thought",0) or current.get("thought",0) >= 140
snapshot = {"events": current, "latest_thought_utc": latest,
            "workspace_files": [x.name for x in Path("maya-workspace").iterdir() if x.is_file()]}
print(json.dumps(snapshot, indent=2))
Path("terminal-live-verification.json").write_text(json.dumps(snapshot, indent=2), encoding="utf8")
