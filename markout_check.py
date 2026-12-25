#!/usr/bin/env python3
"""Mide la evolución del precio medio (markout) en evaluated_v2.csv."""
import csv
from datetime import datetime, timezone
from pathlib import Path
import requests

HEADERS = {"User-Agent": "Mozilla/5.0 (CryptoIVRadar/2.0)"}
EVAL_CSV = Path("evaluated_v2.csv")
OUT_CSV = Path("markout_v2.csv")
FIELDS = [
    "market_id", "token_id", "side", "ts_signal", "ts_now",
    "elapsed_min", "mid_now", "best_bid_now", "best_ask_now",
]


def fetch_top_of_book(token_id: str, timeout: int = 10):
    r = requests.get(
        "https://clob.polymarket.com/book",
        params={"token_id": token_id},
        headers=HEADERS,
        timeout=timeout,
    )
    r.raise_for_status()
    data = r.json()
    bids = [float(x["price"]) for x in data.get("bids", []) if float(x.get("size", 0)) > 0 and 0 < float(x["price"]) < 1]
    asks = [float(x["price"]) for x in data.get("asks", []) if float(x.get("size", 0)) > 0 and 0 < float(x["price"]) < 1]
    best_bid = max(bids) if bids else None
    best_ask = min(asks) if asks else None
    mid = (best_bid + best_ask) / 2.0 if (best_bid is not None and best_ask is not None) else None
    return best_bid, best_ask, mid


def main():
    if not EVAL_CSV.exists() or EVAL_CSV.stat().st_size == 0:
        print("Sin evaluated_v2.csv todavía.")
        return
    now = datetime.now(timezone.utc)
    rows_out = []
    seen = set()

    with EVAL_CSV.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            ts_str = row.get("ts_clob")
            tok = row.get("token_id")
            if not ts_str or not tok:
                continue
            ts_sig = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
            if ts_sig.tzinfo is None:
                ts_sig = ts_sig.replace(tzinfo=timezone.utc)
            elapsed = (now - ts_sig).total_seconds() / 60.0
            if not (1.0 <= elapsed <= 240.0):
                continue
            key = (tok, ts_str)
            if key in seen:
                continue
            seen.add(key)
            try:
                bid, ask, mid = fetch_top_of_book(tok)
                rows_out.append({
                    "market_id": row["market_id"],
                    "token_id": tok,
                    "side": row.get("side", ""),
                    "ts_signal": ts_str,
                    "ts_now": now.isoformat(),
                    "elapsed_min": f"{elapsed:.1f}",
                    "mid_now": "" if mid is None else f"{mid:.5f}",
                    "best_bid_now": "" if bid is None else f"{bid:.5f}",
                    "best_ask_now": "" if ask is None else f"{ask:.5f}",
                })
            except Exception as exc:
                print(f"[ERROR] markout {row['market_id']} ({tok}): {exc}")

    if not rows_out:
        print("Sin señales en las últimas 4 h.")
        return
    write_header = (not OUT_CSV.exists()) or OUT_CSV.stat().st_size == 0
    with OUT_CSV.open("a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if write_header:
            w.writeheader()
        w.writerows(rows_out)
    print(f"Guardadas {len(rows_out)} filas de markout.")


if __name__ == "__main__":
    main()