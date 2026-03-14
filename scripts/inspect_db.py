from __future__ import annotations

import sqlite3
from pathlib import Path


def main() -> None:
    db_path = Path(__file__).resolve().parents[1] / "data" / "crude_oil_forecasting.db"
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    print("table_info", cur.execute("PRAGMA table_info(daily_prices)").fetchall())
    print("sample_rows", cur.execute("SELECT date, typeof(date), wti_close FROM daily_prices LIMIT 5").fetchall())
    print("null_dates", cur.execute('SELECT COUNT(*) FROM daily_prices WHERE "date" IS NULL').fetchone())
    print("empty_dates", cur.execute('SELECT COUNT(*) FROM daily_prices WHERE "date" = ""').fetchone())
    print("quoted", cur.execute('SELECT MIN("date"), MAX("date") FROM daily_prices').fetchone())
    print("bracketed", cur.execute('SELECT MIN([date]), MAX([date]) FROM daily_prices').fetchone())
    print("plain", cur.execute('SELECT MIN(date), MAX(date) FROM daily_prices').fetchone())

    conn.close()


if __name__ == "__main__":
    main()
