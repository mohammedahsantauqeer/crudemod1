from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from src.utils.config_loader import load_config


@contextmanager
def get_connection() -> Iterator[sqlite3.Connection]:
    config = load_config()
    db_path = Path(config["database"]["path"])
    if not db_path.is_absolute():
        db_path = Path(config.get("_meta", {}).get("project_root", Path.cwd())) / db_path
    db_path.parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(db_path)
    connection.execute("PRAGMA journal_mode=WAL;")
    connection.execute("PRAGMA foreign_keys=ON;")
    connection.row_factory = sqlite3.Row

    try:
        yield connection
        connection.commit()
    finally:
        connection.close()
