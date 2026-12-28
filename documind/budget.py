"""Reserve capacity before each provider request. Store only timestamps."""

import sqlite3
import tempfile
import time
from collections import deque
from pathlib import Path


class Budget:
    def __init__(self, path=None, minute=6, daily=100, per_session=12):
        self.path = path or Path(tempfile.gettempdir()) / "documind-usage-v1.sqlite3"
        self.minute = minute
        self.daily = daily
        self.per_session = per_session
        self.events = deque()

    def reserve(self):
        now = time.time()
        while self.events and self.events[0] <= now - 3600:
            self.events.popleft()
        if len(self.events) >= self.per_session:
            return "Session limit reached. Try again in an hour."
        db = sqlite3.connect(self.path, timeout=3)
        try:
            with db:
                db.execute("BEGIN IMMEDIATE")
                db.execute("CREATE TABLE IF NOT EXISTS calls (stamp REAL)")
                db.execute("DELETE FROM calls WHERE stamp <= ?", (now - 86400,))
                day, recent = db.execute(
                    "SELECT count(*), count(CASE WHEN stamp > ? THEN 1 END) FROM calls",
                    (now - 60,),
                ).fetchone()
                if day >= self.daily:
                    return "Shared daily AI limit reached. Try again later."
                if recent >= self.minute:
                    return "Shared AI limit reached. Try again in one minute."
                db.execute("INSERT INTO calls VALUES (?)", (now,))
            self.events.append(now)
        finally:
            db.close()
        return ""
