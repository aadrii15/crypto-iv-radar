#!/usr/bin/env python3
"""crypto-iv-radar V2: smile + varianza total + VWAP/fees + joint Kelly + markout."""
from collections import defaultdict
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import requests
import crypto_iv_v2 as v2

HEADERS = {"User-Agent": "Mozilla/5.0 (CryptoIVRadar/2.0)"}

EVAL_CSV = Path("evaluated_v2.csv")
TRADES_CSV = Path("trades_v2.csv")
INITIAL_BANKROLL = 100.0
DEFAULT_TAKER_FEE_RATE = 0.01
EDGE_THRESHOLD = 0.05
MIN_DEPTH_1C_USD = 20.0
MAX_SLIP = 0.01
DEPTH_CAP_FRAC = 0.25

# Cambia a True SOLO si confirmas en las Rules de Polymarket que liquida con Binance BTCUSDT/ETHUSDT
USE_USDT_BASIS_ADJUST = False

BTC_RE = re.compile(r"\b(bitcoin|btc)\b")
ETH_RE = re.compile(r"\b(ethereum|eth)\b")
RANGE_DASH_RE = re.compile(r"\$\s*[\d,.]+\s*k?\s*[-–—]\s*\$")

EVAL_FIELDS = [
    "ts_spot", "ts_deribit", "ts_clob", "ts_expiry_utc", "expiry_date_utc",
    "hours_to_expiry", "asset", "market_id", "token_id", "market_type", "side",
    "question", "k_low", "k_high", "deribit_index_usd", "binance_spot_usdt",
    "basis_bps", "F_eff", "t_lo_h", "t_hi_h", "extrapolated", "model_prob",
    "gamma_prob", "best_bid", "best_ask", "mid", "vwap_raw", "eff_price",
    "fee_rate", "raw_fee_info", "depth_1c_usd", "edge_net", "mode", "skip_reason",
]

TRADE_FIELDS = [
    "ts_entry", "expiry_date_utc", "ts_expiry_utc", "asset", "market_id",
    "token_id", "market_type", "side", "question", "k_low", "k_high",
    "model_prob", "entry_mid", "vwap_raw", "eff_price", "fee_rate",
    "stake_usd", "shares", "status", "outcome", "pnl_usd",
    "brier_model", "brier_market",
]


def parse_iso(date_str):
    if not date_str:
        return None
    try:
        dt = datetime.fromisoformat(str(date_str).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        return None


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
    if ("between" in q or RANGE_DASH_RE.search(q)) and len(strikes) >= 2:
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
        try:
            r = requests.get(url, headers=HEADERS, timeout=20)
            if r.status_code != 200:
                print(f"[AVISO] Gamma HTTP {r.status_code} en {query}")
                continue
        except Exception as exc:
            print(f"[AVISO] Gamma fallo en {query}: {exc}")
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
                if BTC_RE.search(ql):
                    asset = "BTC"
                elif ETH_RE.search(ql):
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
                if outcomes != ["Yes", "No"] or not prices or not tokens or len(tokens) < 2:
                    continue

                yes_prob = float(prices[0])
                no_prob = float(prices[1])
                if yes_prob <= 0.01 or yes_prob >= 0.99:
                    continue

                raw_fee = {
                    k: m.get(k)
                    for k in ("feesEnabled", "takerBaseFee", "makerBaseFee", "fee")
                    if m.get(k) is not None
                }
                markets.append({
                    "id": mid,
                    "asset": asset,
                    "question": q,
                    "end_dt": end_dt,
                    "hours_left": hours_left,
                    "yes_prob": yes_prob,
                    "no_prob": no_prob,
                    "yes_token": str(tokens[0]),
                    "no_token": str(tokens[1]),
                    "raw_fee_info": json.dumps(raw_fee, separators=(",", ":")) if raw_fee else "",
                })
    return markets


def fetch_book_snapshot(token_id: str, timeout: int = 10):
    ts_clob = datetime.now(timezone.utc).isoformat()
    try:
        r = requests.get(
            "https://clob.polymarket.com/book",
            params={"token_id": token_id},
            headers=HEADERS,
            timeout=timeout,
        )
        if r.status_code != 200:
            print(f"[AVISO] CLOB HTTP {r.status_code} para token {token_id}")
            return ts_clob, [], [], None, None, None
        data = r.json()
        bids = [
            (float(x["price"]), float(x["size"]))
            for x in data.get("bids", [])
            if float(x.get("size", 0)) > 0 and 0.0 < float(x.get("price", 0)) < 1.0
        ]
        asks = [
            (float(x["price"]), float(x["size"]))
            for x in data.get("asks", [])
            if float(x.get("size", 0)) > 0 and 0.0 < float(x.get("price", 0)) < 1.0
        ]
        best_bid = max(p for p, _ in bids) if bids else None
        best_ask = min(p for p, _ in asks) if asks else None
        mid = (best_bid + best_ask) / 2.0 if (best_bid is not None and best_ask is not None) else None
        return ts_clob, bids, asks, best_bid, best_ask, mid
    except Exception as exc:
        print(f"[AVISO] CLOB fallo para token {token_id}: {exc}")
        return ts_clob, [], [], None, None, None


def load_csv(path: Path) -> list[dict]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open(mode="r", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def save_csv(path: Path, fields: list[str], rows: list[dict]):
    with path.open(mode="w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def append_csv(path: Path, fields: list[str], rows: list[dict]):
    if not rows:
        return
    write_header = (not path.exists()) or path.stat().st_size == 0
    with path.open(mode="a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        if write_header:
            w.writeheader()
        w.writerows(rows)


def settle_resolved_trades(rows: list[dict]) -> int:
    updated = 0
    for row in rows:
        if row.get("status") != "OPEN":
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

                eff_entry = float(row["eff_price"])
                stake = float(row["stake_usd"])
                p_mod = float(row["model_prob"])
                mkt_ref = float(row["entry_mid"]) if row.get("entry_mid") else float(row["vwap_raw"])

                pnl = (stake / eff_entry - stake) if outcome == 1 else -stake
                row["status"] = "WON" if outcome == 1 else "LOST"
                row["outcome"] = str(outcome)
                row["pnl_usd"] = f"{pnl:.4f}"
                row["brier_model"] = f"{(p_mod - outcome) ** 2:.5f}"
                row["brier_market"] = f"{(mkt_ref - outcome) ** 2:.5f}"
                updated += 1
        except Exception as exc:
            print(f"[AVISO] Liquidacion fallo en {row.get('market_id')}: {exc}")
            continue
    if updated:
        print(f"-> Operaciones V2 liquidadas: {updated}")
    return updated


def compute_state(rows: list[dict], initial_bankroll: float):
    bankroll = initial_bankroll
    open_total = 0.0
    open_by_day = {}
    traded_ids = set()
    for r in rows:
        traded_ids.add(str(r["market_id"]))
        if r.get("status") == "OPEN":
            s = float(r["stake_usd"])
            open_total += s
            d = r["expiry_date_utc"]
            open_by_day[d] = open_by_day.get(d, 0.0) + s
        elif r.get("pnl_usd"):
            bankroll += float(r["pnl_usd"])
    return bankroll, open_total, open_by_day, traded_ids


def _fmt(val, ndigits=5):
    if val is None or val == "":
        return ""
    return f"{float(val):.{ndigits}f}"


def main():
    now = datetime.now(timezone.utc)
    trade_rows = load_csv(TRADES_CSV)
    settle_resolved_trades(trade_rows)
    bankroll, open_total, open_by_day, traded_ids = compute_state(trade_rows, INITIAL_BANKROLL)

    print(f"Estado V2 -> Banca viva: ${bankroll:.2f} | Abierto: ${open_total:.2f} | IDs previos: {len(traded_ids)}")

    prices_by_asset = {}
    smiles_by_asset = {}
    for asset in ("BTC", "ETH"):
        try:
            prices_by_asset[asset] = v2.fetch_spot_and_basis(asset)
            smiles_by_asset[asset] = v2.fetch_deribit_smiles(asset)
        except Exception as exc:
            print(f"[ERROR] Datos de {asset} no disponibles: {exc}")

    poly_markets = fetch_polymarket_crypto()
    print(f"Analizando {len(poly_markets)} contratos cripto (V2 smile + varianza total)...")

    clusters = defaultdict(list)
    for m in poly_markets:
        key = (m["asset"], m["end_dt"].strftime("%Y-%m-%d %H:%M"))
        clusters[key].append(m)

    eval_rows = []
    new_trades = []

    for (asset, end_str), m_list in sorted(clusters.items()):
        if asset not in prices_by_asset or asset not in smiles_by_asset:
            continue
        prices = prices_by_asset[asset]
        ts_deribit, smiles = smiles_by_asset[asset]
        end_dt = m_list[0]["end_dt"]
        expiry_date_utc = end_dt.strftime("%Y-%m-%d")
        T = max((end_dt - now).total_seconds(), 60.0) / v2.SECONDS_PER_YEAR
        hours_left = (end_dt - now).total_seconds() / 3600.0

        sm = v2.interpolate_smile(smiles, T)
        if sm is None:
            print(f"[SKIP] Sin smile valida para {asset} {end_str}")
            continue

        ratio = prices["usdt_usd_ratio"] if USE_USDT_BASIS_ADJUST else 1.0
        F_eff = sm["F"] * ratio
        k_bounds = (sm["k_min"], sm["k_max"])
        t_lo_h = sm["t_lo"] * 365.0 * 24.0
        t_hi_h = sm["t_hi"] * 365.0 * 24.0

        parsed_items = []
        above_checks = []
        for m in m_list:
            strikes = extract_dollar_strikes(m["question"])
            if not strikes:
                continue
            parsed = classify_market(m["question"], strikes, F_eff)
            if not parsed:
                continue
            m_type, k1, k2 = parsed
            if m_type == "ABOVE":
                p_yes = v2.prob_above(F_eff, k1, T, sm["coef"], k_bounds)
                if p_yes is not None:
                    above_checks.append((k1, p_yes))
            elif m_type == "BELOW":
                p_ab = v2.prob_above(F_eff, k1, T, sm["coef"], k_bounds)
                p_yes = None if p_ab is None else (1.0 - p_ab)
                if p_ab is not None:
                    above_checks.append((k1, p_ab))
            elif m_type == "RANGE":
                p_yes = v2.prob_range(F_eff, k1, k2, T, sm["coef"], k_bounds)
            elif m_type == "TOUCH_UP":
                p_yes = v2.one_touch_up(F_eff, k1, max(sm["coef"][0], 0.05), T)
            elif m_type == "TOUCH_DOWN":
                p_yes = v2.one_touch_down(F_eff, k1, max(sm["coef"][0], 0.05), T)
            else:
                continue
            if p_yes is None:
                continue
            parsed_items.append((m, m_type, k1, k2, p_yes))

        mono_ok = v2.check_cluster_monotonicity(above_checks)
        paper_candidates = []

        for m, m_type, k1, k2, p_yes in parsed_items:
            fee_rate = DEFAULT_TAKER_FEE_RATE
            side_specs = [
                ("YES", p_yes, m["yes_prob"], m["yes_token"]),
                ("NO", 1.0 - p_yes, m["no_prob"], m["no_token"]),
            ]
            for side, mod_p, gamma_p, token_id in side_specs:
                ts_clob, _, asks, best_bid, best_ask, mid = fetch_book_snapshot(token_id)
                vwap_info = v2.vwap_buy_from_asks(
                    asks,
                    max_usd=max(bankroll * 0.08, 1.0),
                    max_slip=MAX_SLIP,
                    depth_cap_frac=DEPTH_CAP_FRAC,
                    fee_rate=fee_rate,
                )

                vwap_raw = vwap_info["vwap_raw"] if vwap_info else None
                eff_price = vwap_info["eff_price"] if vwap_info else None
                depth_1c = vwap_info["depth_1c_usd"] if vwap_info else 0.0
                edge_net = (mod_p - eff_price) if eff_price is not None else None

                is_paper_scope = (
                    asset == "BTC"
                    and hours_left < 12.0
                    and m_type in ("ABOVE", "BELOW", "RANGE")
                )
                mode = "PAPER" if is_paper_scope else "SHADOW"

                skip_reason = ""
                if not mono_ok:
                    skip_reason = "monotonicity_fail"
                elif vwap_info is None:
                    skip_reason = "empty_book"
                elif not (0.02 <= best_ask <= 0.98):
                    skip_reason = "price_out_of_bounds"
                elif depth_1c < MIN_DEPTH_1C_USD:
                    skip_reason = "low_depth_1c"
                elif edge_net < EDGE_THRESHOLD:
                    skip_reason = "edge_below_threshold"
                elif str(m["id"]) in traded_ids:
                    skip_reason = "already_traded_market_id"
                elif mode == "SHADOW":
                    skip_reason = "shadow_only"

                eval_rows.append({
                    "ts_spot": prices["ts_spot"],
                    "ts_deribit": ts_deribit,
                    "ts_clob": ts_clob,
                    "ts_expiry_utc": end_dt.isoformat(),
                    "expiry_date_utc": expiry_date_utc,
                    "hours_to_expiry": f"{hours_left:.3f}",
                    "asset": asset,
                    "market_id": m["id"],
                    "token_id": token_id,
                    "market_type": m_type,
                    "side": side,
                    "question": m["question"],
                    "k_low": _fmt(k1, 2),
                    "k_high": _fmt(k2, 2),
                    "deribit_index_usd": _fmt(prices["deribit_index_usd"], 2),
                    "binance_spot_usdt": _fmt(prices["binance_spot_usdt"], 2),
                    "basis_bps": _fmt(prices["basis_bps"], 2),
                    "F_eff": _fmt(F_eff, 2),
                    "t_lo_h": f"{t_lo_h:.2f}",
                    "t_hi_h": f"{t_hi_h:.2f}",
                    "extrapolated": str(sm["extrapolated"]),
                    "model_prob": _fmt(mod_p, 5),
                    "gamma_prob": _fmt(gamma_p, 5),
                    "best_bid": _fmt(best_bid, 4),
                    "best_ask": _fmt(best_ask, 4),
                    "mid": _fmt(mid, 4),
                    "vwap_raw": _fmt(vwap_raw, 4),
                    "eff_price": _fmt(eff_price, 5),
                    "fee_rate": f"{fee_rate:.4f}",
                    "raw_fee_info": m["raw_fee_info"],
                    "depth_1c_usd": f"{depth_1c:.2f}",
                    "edge_net": _fmt(edge_net, 5),
                    "mode": mode,
                    "skip_reason": skip_reason,
                })

                if skip_reason == "" and mode == "PAPER":
                    if m_type == "ABOVE":
                        wins_fn = (lambda s, k=k1: s > k) if side == "YES" else (lambda s, k=k1: s <= k)
                    elif m_type == "BELOW":
                        wins_fn = (lambda s, k=k1: s <= k) if side == "YES" else (lambda s, k=k1: s > k)
                    else:
                        wins_fn = (
                            (lambda s, lo=k1, hi=k2: lo < s <= hi)
                            if side == "YES"
                            else (lambda s, lo=k1, hi=k2: not (lo < s <= hi))
                        )
                    paper_candidates.append({
                        "market_id": m["id"],
                        "token_id": token_id,
                        "expiry_date_utc": expiry_date_utc,
                        "ts_expiry_utc": end_dt.isoformat(),
                        "asset": asset,
                        "market_type": m_type,
                        "side": side,
                        "question": m["question"],
                        "k_low": _fmt(k1, 2),
                        "k_high": _fmt(k2, 2),
                        "model_prob": mod_p,
                        "entry_mid": mid,
                        "vwap_raw": vwap_raw,
                        "eff_price": eff_price,
                        "fee_rate": fee_rate,
                        "edge_net": edge_net,
                        "max_fillable_usd": vwap_info["max_fillable_usd"],
                        "wins_fn": wins_fn,
                    })

        if paper_candidates:
            scenarios = v2.quantile_scenarios(F_eff, T, sm["coef"], k_bounds, n=400)
            sized = v2.size_cluster(
                paper_candidates,
                scenarios,
                bankroll=bankroll,
                open_exposure_total=open_total,
                open_exposure_by_day=open_by_day,
                traded_market_ids=traded_ids,
                fraction=0.10,
                block_cap=0.08,
                day_cap=0.12,
                portfolio_cap=0.25,
                min_stake_usd=1.0,
            )
            for tr in sized:
                row = {
                    "ts_entry": now.isoformat(),
                    "expiry_date_utc": tr["expiry_date_utc"],
                    "ts_expiry_utc": tr["ts_expiry_utc"],
                    "asset": tr["asset"],
                    "market_id": tr["market_id"],
                    "token_id": tr["token_id"],
                    "market_type": tr["market_type"],
                    "side": tr["side"],
                    "question": tr["question"],
                    "k_low": tr["k_low"],
                    "k_high": tr["k_high"],
                    "model_prob": f"{tr['model_prob']:.5f}",
                    "entry_mid": _fmt(tr["entry_mid"], 4),
                    "vwap_raw": f"{tr['vwap_raw']:.4f}",
                    "eff_price": f"{tr['eff_price']:.5f}",
                    "fee_rate": f"{tr['fee_rate']:.4f}",
                    "stake_usd": f"{tr['stake_usd']:.2f}",
                    "shares": f"{tr['shares']:.4f}",
                    "status": "OPEN",
                    "outcome": "",
                    "pnl_usd": "",
                    "brier_model": "",
                    "brier_market": "",
                }
                trade_rows.append(row)
                new_trades.append(row)
                open_total += tr["stake_usd"]
                open_by_day[tr["expiry_date_utc"]] = open_by_day.get(tr["expiry_date_utc"], 0.0) + tr["stake_usd"]
                traded_ids.add(str(tr["market_id"]))
                print(
                    f"[PAPER {tr['side']}] {tr['asset']} {tr['question']} | "
                    f"Mod={tr['model_prob']*100:.1f}% vs Eff={tr['eff_price']*100:.2f}% | "
                    f"Edge={tr['edge_net']*100:+.1f}% | Stake=${tr['stake_usd']:.2f}"
                )

    append_csv(EVAL_CSV, EVAL_FIELDS, eval_rows)
    save_csv(TRADES_CSV, TRADE_FIELDS, trade_rows)
    closed = [r for r in trade_rows if r.get("status") in ("WON", "LOST")]
    total_pnl = sum(float(r["pnl_usd"]) for r in closed) if closed else 0.0
    print(
        f"\nResumen V2: {len(eval_rows)} evaluadas | {len(new_trades)} trades PAPER nuevos | "
        f"Abierto=${open_total:.2f}/{bankroll:.2f} | Cerradas={len(closed)} | PnL=${total_pnl:+.2f}"
    )


if __name__ == "__main__":
    main()