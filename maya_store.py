import base64
import os
import re
import sqlite3
import stat
import tempfile
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

PROJECT_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}\Z")
FILE_LIMIT = 64
BYTE_LIMIT = 64_000


class Memory:
    def __init__(self, path):
        self.path = path
        with self.connect() as db:
            db.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS events(
                    id INTEGER PRIMARY KEY AUTOINCREMENT, at TEXT NOT NULL, kind TEXT NOT NULL,
                    text TEXT NOT NULL, ref INTEGER UNIQUE
                );
                CREATE INDEX IF NOT EXISTS events_kind ON events(kind, id);
                CREATE VIRTUAL TABLE IF NOT EXISTS user_memory USING fts5(text);
                CREATE TRIGGER IF NOT EXISTS index_user_event AFTER INSERT ON events WHEN new.kind = 'user'
                BEGIN INSERT INTO user_memory(rowid, text) VALUES(new.id, new.text); END;
            """)

    def connect(self):
        db = sqlite3.connect(self.path, timeout=8, isolation_level=None)
        db.row_factory = sqlite3.Row
        return closing(db)

    def add(self, kind, text, ref=None):
        with self.connect() as db:
            event = db.execute(
                "INSERT INTO events(at, kind, text, ref) VALUES(?,?,?,?)",
                (datetime.now(timezone.utc).isoformat(timespec="seconds"), kind, text, ref),
            ).lastrowid
            retain = {"observation": 36, "thought": 140}.get(kind)
            if retain:
                db.execute(
                    "DELETE FROM events WHERE kind=? AND id < (SELECT id FROM events WHERE kind=? ORDER BY id DESC LIMIT 1 OFFSET ?)",
                    (kind, kind, retain - 1),
                )
            return event

    def pending(self):
        with self.connect() as db:
            return db.execute("""
                SELECT id, kind, text FROM events AS user WHERE kind IN ('user', 'request', 'run', 'delete')
                AND NOT EXISTS (SELECT 1 FROM events AS answer WHERE answer.ref=user.id)
                ORDER BY id LIMIT 1
            """).fetchone()

    def previous_turns(self, before):
        with self.connect() as db:
            return db.execute("""
                SELECT source.id, source.text, reply.text AS answer
                FROM events AS source JOIN events AS reply ON reply.ref=source.id
                WHERE source.kind IN ('user', 'request', 'run', 'delete') AND reply.kind='reply' AND source.id < ?
                ORDER BY source.id DESC LIMIT 4
            """, (before,)).fetchall()

    def recall(self, question, before, recent_ids):
        common = set("what does this that from your with have want would could about where when which will know give tell please remember".split())
        words = list(dict.fromkeys(
            word for word in re.findall(r"[a-z0-9]{3,}", question.lower()) if word not in common
        ))[:16]
        if not words:
            return []
        with self.connect() as db:
            rows = db.execute("""
                SELECT events.id, events.text FROM user_memory JOIN events ON events.id=user_memory.rowid
                WHERE user_memory MATCH ? AND events.id < ? ORDER BY bm25(user_memory), events.id DESC LIMIT 8
            """, (" OR ".join(words), before)).fetchall()
        return [row["text"] for row in rows if row["id"] not in recent_ids][:3]

    def recent(self, kind, size=1):
        with self.connect() as db:
            return db.execute(
                "SELECT id, at, text FROM events WHERE kind=? ORDER BY id DESC LIMIT ?", (kind, size)
            ).fetchall()


class Workspace:
    def __init__(self, root):
        self.root = root.absolute()
        self.root.mkdir(exist_ok=True)
        self.validate_root()

    def validate_root(self):
        info = self.root.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise ValueError("The workspace must be a regular directory.")

    def path(self, name):
        self.validate_root()
        reserved = {"CON", "PRN", "AUX", "NUL", *(f"{p}{i}" for p in ("COM", "LPT") for i in range(10))}
        if not PROJECT_NAME.fullmatch(name) or name.endswith(".") or name.split(".")[0].upper() in reserved:
            raise ValueError("Use a simple filename within Maya's workspace.")
        path = self.root / name
        try:
            info = path.lstat()
        except FileNotFoundError:
            return path
        if not stat.S_ISREG(info.st_mode) or info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise ValueError("Only regular workspace files can be opened.")
        return path

    def names(self):
        self.validate_root()
        names = []
        for entry in self.root.iterdir():
            if entry.name.startswith("."):
                continue
            try:
                self.path(entry.name)
            except (OSError, ValueError):
                continue
            names.append(entry.name)
        return sorted(names)

    def read_bytes(self, name):
        with self.path(name).open("rb") as file:
            data = file.read(BYTE_LIMIT + 1)
        if len(data) > BYTE_LIMIT:
            raise ValueError("This file exceeds the room size limit.")
        return data

    def read(self, name):
        data = self.read_bytes(name)
        try:
            return data.decode("utf-8")
        except UnicodeDecodeError:
            preview = base64.b64encode(data[:72]).decode("ascii")
            return f"{name} is binary ({len(data)} bytes). Opening bytes in Base64: {preview}"

    def trash(self, name):
        target = self.path(name)
        recycle = self.root / ".trash"
        recycle.mkdir(exist_ok=True)
        info = recycle.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise ValueError("The room's trash must be a regular directory.")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S-%f")
        slot = recycle / f"{stamp}-{target.name}"
        target.rename(slot)
        return slot

    def write(self, name, content):
        if not content.strip():
            raise ValueError("The workspace action contained no text.")
        return self.write_bytes(name, content.encode("utf-8"))

    def write_bytes(self, name, payload):
        if len(payload) > BYTE_LIMIT:
            raise ValueError("The file exceeded Maya's per-file limit.")
        target = self.path(name)
        if not target.exists() and len(self.names()) >= FILE_LIMIT:
            raise ValueError("Maya's workspace is full.")
        with tempfile.NamedTemporaryFile(dir=self.root, prefix=".maya-", delete=False) as file:
            temporary = Path(file.name)
            file.write(payload)
        try:
            os.replace(temporary, self.path(name))
        finally:
            temporary.unlink(missing_ok=True)
        return target



