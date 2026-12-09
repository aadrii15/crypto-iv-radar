import csv
import json
import math
import os
import re
from datetime import datetime, timezone
import requests

HEADERS = {"User-Agent": "Mozilla/5.0 (CryptoIVRadar/2.0)"}
CSV_FILE = "paper_trades_crypto.csv"
BANKROLL_USD = 100.0
KELLY_FRACTION = 0.25

MONTHS = {
    "JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6,
    "JUL": 7, "AUG": 8, "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12
}

CSV_FIELDS = [
    "timestamp_utc", "asset", "market_type", "side", "question",
    "end_utc", "market_id", "forward_usd", "atm_iv", "model_prob",
    "clob_ask", "edge_net", "depth_usd", "stake_usd", "status",
    "outcome", "pnl_usd", "brier_model", "brier_market"
]


def norm_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def bs_prob_above(F, K, sigma, T):
    if T <= 0 or sigma <= 0 or F <= 0 or K <= 0:
        return 1.0 if F > K else 0.0
    vol_sqrt_t = sigma * math.sqrt(T)
    d2 = (math.log(F / K) - 0.5 * (sigma ** 2) * T) / vol_sqrt_t
    return norm_cdf(d2)


def one_touch_up(F, H, sigma, T):
    if F >= H:
        return 1.0
    if T <= 0 or sigma <= 0:
        return 0.0
    vol_sqrt_t = sigma * math.sqrt(T)
    d1 = (math.log(F / H) + 0.5 * (sigma ** 2) * T) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    return min(1.0, norm_cdf(d2) + (F / H) * norm_cdf(d1))


def one_touch_down(F, L, sigma, T):
    if F <= L:
        return 1.0
    if T <= 0 or sigma <= 0:
        return 0.0
    vol_sqrt_t = sigma * math.sqrt(T)
    d1 = (math.log(F / L) + 0.5 * (sigma ** 2) * T) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    return min(1.0, norm_cdf(-d2) + (F / L) * norm_cdf(-d1))


def parse_iso(date_str):
    if not date_str:
        return None
    try:
        return datetime.fromisoformat(str(date_str).replace("Z", "+00:00"))
    except Exception:
        return None


def get_deribit_surface(currency):
    url = f"https://www.deribit.com/api/v2/public/get_book_summary_by_currency?currency={currency}&kind=option"
    r = requests.get(url, headers=HEADERS, timeout=20)
    r.raise_for_status()
    expiries = {}

    for item in r.json().get("result", []):
        iv = item.get("mark_iv")
        fwd = item.get("underlying_price")
        name = item.get("instrument_name", "")
        if not iv or not fwd or iv <= 0:
            continue

        parts = name.split("-")
        if len(parts) != 4:
            continue

        m = re.match(r"^(\d{1,2})([A-Z]{3})(\d{2})$", parts[1])
        if not m:
            continue

        day, mon_str, yr = int(m.group(1)), m.group(2), 2000 + int(m.group(3))
        mon = MONTHS.get(mon_str)
        if not mon:
            continue

        exp_dt = datetime(yr, mon, day, 8, 0, 0, tzinfo=timezone.utc)
        strike = float(parts[2])

        expiries.setdefault(exp_dt, {"forward": float(fwd), "strikes": {}})
        expiries[exp_dt]["strikes"][strike] = float(iv) / 100.0

    return expiries


def get_atm_forward_and_iv(expiries, target_dt):
    """Interpola la IV At-The-Money (ATM) en el precio forward actual para evitar el sesgo de colas."""
    if not expiries:
        return None, None
    closest_exp = min(expiries.keys(), key=lambda d: abs((d - target_dt).total_seconds()))
    exp_data = expiries[closest_exp]
    F = exp_data["forward"]
    strikes_dict = exp_data["strikes"]
    if not strikes_dict:
        return None, None

    sorted_k = sorted(strikes_dict.keys())
    if F <= sorted_k[0]:
        iv = strikes_dict[sorted_k[0]]
    elif F >= sorted_k[-1]:
        iv = strikes_dict[sorted_k[-1]]
    else:
        lo = max(k for k in sorted_k if k <= F)
        hi = min(k for k in sorted_k if k >= F)
        if lo == hi:
            iv = strikes_dict[lo]
        else:
            w = (F - lo) / (hi - lo)
            iv = strikes_dict[lo] * (1 - w) + strikes_dict[hi] * w

    return F, iv


def extract_dollar_strikes(text):
    matches = re.findall(r"\$\s*([\d,]+(?:\.\d+)?)\s*(k)?\b", text.lower())
    vals = []
    for num_str, is_k in matches:
        v = float(num_str.replace(",", ""))
        if is_k:
            v *= 1000.0
        if v >= 100:
            vals.append(v)
    return vals


def classify_market(question, strikes, spot):
    q = question.lower()
    if not strikes:
        return None

    if ("between" in q or "-" in q) and len(strikes) >= 2:
        k1, k2 = min(strikes[0], strikes[1]), max(strikes[0], strikes[1])
        return ("RANGE", k1, k2)

    k = strikes[0]
    if any(w in q for w in ["reach", "hit", "touch"]):
        if any(w in q for w in ["dip", "drop", "fall", "below", "under"]) or k < spot * 0.96:
            return ("TOUCH_DOWN", k, None)
        return ("TOUCH_UP", k, None)

    if any(w in q for w in ["above", "over", "greater", "higher", "at least"]):
        return ("ABOVE", k, None)

    if any(w in q for w in ["below", "under", "less", "lower"]):
        return ("BELOW", k, None)

    return None


def fetch_polymarket_crypto():
    now = datetime.now(timezone.utc)
    markets = []
    seen_ids = set()

    for query in ["tag_slug=crypto&limit=150", "limit=200&offset=0", "limit=200&offset=200"]:
        url = f"https://gamma-api.polymarket.com/events?closed=false&active=true&order=volume24hr&ascending=false&{query}"
        r = requests.get(url, headers=HEADERS, timeout=20)
        if r.status_code != 200:
            continue

        for ev in r.json():
            ev_title = (ev.get("title") or "").lower()
            for m in ev.get("markets", []):
                mid = str(m.get("id"))
                if mid in seen_ids or m.get("closed") or not m.get("active"):
                    continue
                seen_ids.add(mid)

                q = (m.get("question") or "").strip()
                ql = f"{ev_title} {q.lower()}"
                if "bitcoin" in ql or "btc" in ql:
                    asset = "BTC"
                elif "ethereum" in ql or "eth" in ql:
                    asset = "ETH"
                else:
                    continue

                end_dt = parse_iso(m.get("endDate") or ev.get("endDate"))
                if not end_dt:
                    continue
                hours_left = (end_dt - now).total_seconds() / 3600.0
                if not (2.0 <= hours_left <= 14 * 24):
                    continue

                outcomes = m.get("outcomes")
                prices = m.get("outcomePrices")
                tokens = m.get("clobTokenIds")
                if isinstance(outcomes, str):
                    outcomes = json.loads(outcomes)
                if isinstance(prices, str):
                    prices = json.loads(prices)
                if isinstance(tokens, str):
                    tokens = json.loads(tokens)
                if outcomes != ["Yes", "No"] or not prices or len(tokens) < 2:
                    continue

                yes_prob = float(prices[0])
                no_prob = float(prices[1])
                if yes_prob <= 0.01 or yes_prob >= 0.99:
                    continue

                markets.append({
                    "id": mid,
                    "asset": asset,
                    "question": q,
                    "end_dt": end_dt,
                    "yes_prob": yes_prob,
                    "no_prob": no_prob,
                    "yes_token": tokens[0],
                    "no_token": tokens[1],
                })
    return markets


def get_clob_best_ask(token_id):
    try:
        url = f"https://clob.polymarket.com/book?token_id={token_id}"
        r = requests.get(url, headers=HEADERS, timeout=10)
        if r.status_code != 200:
            return None, 0.0
        asks = r.json().get("asks", [])
        if not asks:
            return None, 0.0
        asks_sorted = sorted(asks, key=lambda x: float(x["price"]))
        best_price = float(asks_sorted[0]["price"])
        depth_usd = sum(
            float(a["price"]) * float(a["size"])
            for a in asks_sorted
            if float(a["price"]) <= best_price + 0.02
        )
        return best_price, depth_usd
    except Exception:
        return None, 0.0


def load_trades():
    if not os.path.exists(CSV_FILE):
        return []
    with open(CSV_FILE, mode="r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save_trades(rows):
    with open(CSV_FILE, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def settle_resolved_trades(rows):
    updated = 0
    for row in rows:
        if row["status"] != "OPEN":
            continue
        url = f"https://gamma-api.polymarket.com/markets/{row['market_id']}"
        try:
            r = requests.get(url, headers=HEADERS, timeout=10)
            if r.status_code != 200:
                continue
            m = r.json()
            if not m.get("closed"):
                continue
            prices = m.get("outcomePrices")
            if isinstance(prices, str):
                prices = json.loads(prices)
            if not prices:
                continue

            yes_final = float(prices[0])
            if yes_final >= 0.99 or yes_final <= 0.01:
                yes_won = (yes_final >= 0.99)
                won = yes_won if row["side"] == "YES" else (not yes_won)
                outcome = 1 if won else 0

                entry = float(row["clob_ask"])
                stake = float(row["stake_usd"])
                p_mod = float(row["model_prob"])

                pnl = (stake / entry - stake) if outcome == 1 else -stake
                row["status"] = "WON" if outcome == 1 else "LOST"
                row["outcome"] = str(outcome)
                row["pnl_usd"] = f"{pnl:.2f}"
                row["brier_model"] = f"{(p_mod - outcome) ** 2:.4f}"
                row["brier_market"] = f"{(entry - outcome) ** 2:.4f}"
                updated += 1
        except Exception:
            continue
    if updated:
        print(f"-> Operaciones cripto liquidadas automáticamente: {updated}")


def main():
    now = datetime.now(timezone.utc)
    rows = load_trades()
    settle_resolved_trades(rows)

    existing_keys = {(r["market_id"], r["side"]) for r in rows}
    surfaces = {
        "BTC": get_deribit_surface("BTC"),
        "ETH": get_deribit_surface("ETH"),
    }
    poly_markets = fetch_polymarket_crypto()
    new_signals = 0

    print(f"Analizando {len(poly_markets)} contratos cripto vs Deribit IV ATM...\n")

    for m in poly_markets:
        asset = m["asset"]
        strikes = extract_dollar_strikes(m["question"])
        if not strikes:
            continue

        F, atm_iv = get_atm_forward_and_iv(surfaces[asset], m["end_dt"])
        if not F or not atm_iv:
            continue

        parsed = classify_market(m["question"], strikes, F)
        if not parsed:
            continue

        m_type, k1, k2 = parsed
        T = max((m["end_dt"] - now).total_seconds(), 1800) / (365.25 * 86400.0)

        if m_type == "ABOVE":
            prob_yes = bs_prob_above(F, k1, atm_iv, T)
        elif m_type == "BELOW":
            prob_yes = 1.0 - bs_prob_above(F, k1, atm_iv, T)
        elif m_type == "RANGE":
            prob_yes = max(0.0, bs_prob_above(F, k1, atm_iv, T) - bs_prob_above(F, k2, atm_iv, T))
        elif m_type == "TOUCH_UP":
            prob_yes = one_touch_up(F, k1, atm_iv, T)
        elif m_type == "TOUCH_DOWN":
            prob_yes = one_touch_down(F, k1, atm_iv, T)
        else:
            continue

        prob_no = 1.0 - prob_yes
        candidates = [
            ("YES", prob_yes, m["yes_prob"], m["yes_token"]),
            ("NO", prob_no, m["no_prob"], m["no_token"]),
        ]

        for side, mod_p, poly_mid, token_id in candidates:
            if mod_p < 0.20 or (mod_p - poly_mid) < 0.06:
                continue

            best_ask, depth_usd = get_clob_best_ask(token_id)
            if not best_ask or best_ask >= 0.88 or depth_usd < 20.0:
                continue

            edge_net = mod_p - best_ask
            if edge_net < 0.05:
                continue

            kelly_full = (mod_p - best_ask) / (1.0 - best_ask)
            stake = round(min(BANKROLL_USD * KELLY_FRACTION * kelly_full, BANKROLL_USD * 0.15, depth_usd), 2)
            if stake < 1.0:
                continue

            end_str = m["end_dt"].strftime("%Y-%m-%d %H:%M")
            print(
                f"[SEÑAL {side}] [{asset}] {m['question']} (cierre {end_str})\n"
                f"   Modelo ATM: {mod_p*100:.1f}% vs Ask real: {best_ask*100:.1f}% | "
                f"Edge: +{edge_net*100:.1f}% | Kelly Stake: ${stake:.2f} (Liq: ${depth_usd:.0f})"
            )

            key = (m["id"], side)
            if key not in existing_keys:
                rows.append({
                    "timestamp_utc": now.strftime("%Y-%m-%d %H:%M:%S"),
                    "asset": asset,
                    "market_type": m_type,
                    "side": side,
                    "question": m["question"],
                    "end_utc": end_str,
                    "market_id": m["id"],
                    "forward_usd": f"{F:.2f}",
                    "atm_iv": f"{atm_iv:.4f}",
                    "model_prob": f"{mod_p:.4f}",
                    "clob_ask": f"{best_ask:.4f}",
                    "edge_net": f"{edge_net:.4f}",
                    "depth_usd": f"{depth_usd:.2f}",
                    "stake_usd": f"{stake:.2f}",
                    "status": "OPEN",
                    "outcome": "",
                    "pnl_usd": "",
                    "brier_model": "",
                    "brier_market": "",
                })
                existing_keys.add(key)
                new_signals += 1

    save_trades(rows)
    closed = [r for r in rows if r["status"] in ("WON", "LOST")]
    total_pnl = sum(float(r["pnl_usd"]) for r in closed) if closed else 0.0
    print(f"\nResumen: {new_signals} señales nuevas | Total histórico: {len(rows)} | Cerradas: {len(closed)} | PnL simulado: ${total_pnl:+.2f}")


if __name__ == "__main__":
    main()
    