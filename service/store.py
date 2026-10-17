"""SQLite event log and responses with one process owning a database."""
# SPDX-License-Identifier: GPL-3.0-only
import json
from pathlib import Path
import sqlite3


class EventStore:
    def __init__(self,path,policy_hash):
        path = Path(path)
        path.parent.mkdir(parents=True,exist_ok=True)
        self.lease = path.with_suffix('.lock').open('a+b')
        self.db = None
        try:
            self.lease.seek(0,2)
            if self.lease.tell()==0:
                self.lease.write(b'0')
                self.lease.flush()
            self.lease.seek(0)
            if __import__('os').name=='nt':
                import msvcrt
                msvcrt.locking(self.lease.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(self.lease.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            self.db = sqlite3.connect(path,check_same_thread=False,isolation_level=None)
            self.db.execute('PRAGMA journal_mode=WAL')
            self.db.execute('PRAGMA synchronous=FULL')
            self.db.execute('CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)')
            self.db.execute('CREATE TABLE IF NOT EXISTS events (seq INTEGER PRIMARY KEY, kind TEXT NOT NULL, request_id TEXT NOT NULL, payload TEXT NOT NULL, response TEXT NOT NULL, UNIQUE(kind,request_id))')
            value = self.db.execute("SELECT value FROM metadata WHERE key='policy_hash'").fetchone()
            if value and value[0]!=policy_hash:
                raise ValueError('Database belongs to a different policy')
            self.db.execute("INSERT OR IGNORE INTO metadata VALUES ('policy_hash',?)",(policy_hash,))
        except Exception:
            self.close()
            raise

    def cached(self,kind,request_id):
        return self.db.execute('SELECT payload,response FROM events WHERE kind=? AND request_id=?',
                               (kind,request_id)).fetchone()

    def events(self):
        return self.db.execute('SELECT kind,payload,response FROM events ORDER BY seq').fetchall()

    def append(self,kind,request_id,payload,response):
        self.db.execute('BEGIN IMMEDIATE')
        try:
            self.db.execute('INSERT INTO events(kind,request_id,payload,response) VALUES (?,?,?,?)',
                            (kind,request_id,payload,json.dumps(response,sort_keys=True,allow_nan=False)))
            self.db.execute('COMMIT')
        except Exception:
            self.db.execute('ROLLBACK')
            raise

    def close(self):
        if self.db is not None:
            self.db.close()
            self.db = None
        self.lease.close()
