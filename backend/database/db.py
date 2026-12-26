# -*- coding: utf-8 -*-
import json
import sqlite3
from pathlib import Path
from config import Config

def _connect():
    Path(Config.DATABASE_PATH).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(Config.DATABASE_PATH))
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    with _connect() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS detection_records (
                id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                image_url TEXT NOT NULL,
                result_image_url TEXT NOT NULL,
                total_defects INTEGER NOT NULL,
                detections_json TEXT NOT NULL,
                inference_ms REAL NOT NULL,
                device TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)

def insert_record(data):
    with _connect() as conn:
        conn.execute("""
            INSERT INTO detection_records
            (id, filename, image_url, result_image_url, total_defects,
             detections_json, inference_ms, device, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            data["id"], data["filename"], data["image_url"],
            data["result_image_url"], data["total_defects"],
            json.dumps(data["detections"], ensure_ascii=False),
            data["inference_ms"], data["device"], data["created_at"]
        ))

def _row_to_dict(row):
    if row is None:
        return None
    item = dict(row)
    item["detections"] = json.loads(item.pop("detections_json"))
    return item

def get_record(record_id):
    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM detection_records WHERE id = ?", (record_id,)
        ).fetchone()
    return _row_to_dict(row)

def list_records(limit=50):
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM detection_records ORDER BY created_at DESC LIMIT ?",
            (limit,)
        ).fetchall()
    return [_row_to_dict(row) for row in rows]
