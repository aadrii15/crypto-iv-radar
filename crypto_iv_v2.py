#!/usr/bin/env python3
"""Núcleo cuantitativo para crypto-iv-radar V2 (stdlib + requests)."""
from collections import defaultdict
from datetime import datetime, timezone
import math
from statistics import NormalDist, median
import requests

ND = NormalDist()
SECONDS_PER_YEAR = 365.0 * 86400.0
HEADERS = {"User-Agent": "Mozilla/5.0 (CryptoIVRadar/2.0)"}


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> datetime:
    first = datetime(year, month, 1, tzinfo=timezone.utc)
    delta = (weekday - first.weekday()) % 7
    return datetime(year, month, 1 + delta + 7 * (n - 1), tzinfo=timezone.utc)


def expiry_12et_utc(date_str: str) -> datetime:
    """Convierte 'YYYY-MM-DD' 12:00 ET a UTC (DST EE. UU., sin requerir tzdata)."""
    y, m, d = (int(x) for x in date_str.split("-"))
    try:
        from zoneinfo import ZoneInfo
        return datetime(y, m, d, 12, 0, tzinfo=ZoneInfo("America/New_York")).astimezone(timezone.utc)
    except Exception:
        dst_start = _nth_weekday(y, 3, 6, 2).replace(hour=7)
        dst_end = _nth_weekday(y, 11, 6, 1).replace(hour=6)
        probe = datetime(y, m, d, 17, 0, tzinfo=timezone.utc)
        offset_h = 4 if (dst_start <= probe < dst_end) else 5
        return datetime(y, m, d, 12 + offset_h, 0, tzinfo=timezone.utc)


def fetch_spot_and_basis(asset: str = "BTC", timeout: int = 15) -> dict:
    """Lee índice USD de Deribit y spot USDT del mirror público de Binance."""
    ts_start = datetime.now(timezone.utc).isoformat()
    r_idx = requests.get(
        "https://www.deribit.com/api/v2/public/get_index_price",
        params={"index_name": f"{asset.lower()}_usd"},
        headers=HEADERS,
        timeout=timeout,
    )
    r_idx.raise_for_status()
    deribit_idx = float(r_idx.json()["result"]["index_price"])

    binance_spot = None
    try:
        r_bn = requests.get(
            "https://data-api.binance.vision/api/v3/ticker/price",
            params={"symbol": f"{asset.upper()}USDT"},
            headers=HEADERS,
            timeout=timeout,
        )
        r_bn.raise_for_status()
        binance_spot = float(r_bn.json()["price"])
    except Exception as exc:
        print(f"[AVISO] Binance spot fallo para {asset}: {exc}")
        binance_spot = None

    ts_end = datetime.now(timezone.utc).isoformat()
    ratio = (binance_spot / deribit_idx) if (binance_spot and deribit_idx > 0) else 1.0
    return {
        "ts_spot_start": ts_start,
        "ts_spot": ts_end,
        "deribit_index_usd": deribit_idx,
        "binance_spot_usdt": binance_spot,
        "usdt_usd_ratio": ratio,
        "basis_bps": (ratio - 1.0) * 10000.0 if binance_spot else None,
    }


def _fit_weighted_quadratic(xs, ys, ws):
    if len(xs) < 3:
        return None
    s = [sum(w * (x ** i) for x, w in zip(xs, ws)) for i in range(5)]
    v = [sum(w * y * (x ** i) for x, y, w in zip(xs, ys, ws)) for i in range(3)]
    m = [[s[i + j] for j in range(3)] + [v[i]] for i in range(3)]
    for i in range(3):
        pivot = max(range(i, 3), key=lambda r: abs(m[r][i]))
        if abs(m[pivot][i]) < 1e-12:
            return None
        m[i], m[pivot] = m[pivot], m[i]
        for r in range(i + 1, 3):
            f = m[r][i] / m[i][i]
            m[r] = [a - f * b for a, b in zip(m[r], m[i])]
    sol = [0.0] * 3
    for i in (2, 1, 0):
        sol[i] = (m[i][3] - sum(m[i][j] * sol[j] for j in range(i + 1, 3))) / m[i][i]
    return tuple(sol)


def fit_smile_safe(pts):
    """Ajusta sigma(k) = a + b*k + c*k^2; si es cóncava o inestable, cae a lineal."""
    if len({round(k, 6) for k, _ in pts}) < 4:
        return None
    width = max(max(abs(k) for k, _ in pts), 0.03)
    xs, ys = zip(*pts)
    ws = [math.exp(-2.0 * (x / width) ** 2) for x in xs]
    coef = _fit_weighted_quadratic(xs, ys, ws)
    if coef is not None:
        a, b, c = coef
        if 0.05 <= a <= 4.0 and c >= -0.5:
            return (a, b, c)

    sw = sum(ws)
    mx = sum(w * x for x, w in zip(xs, ws)) / sw
    my = sum(w * y for w, y in zip(ws, ys)) / sw
    denom = sum(w * (x - mx) ** 2 for x, w in zip(xs, ws))
    if denom < 1e-12:
        return None
    slope = sum(w * (x - mx) * (y - my) for x, y, w in zip(xs, ys, ws)) / denom
    a_lin = my - slope * mx
    if 0.05 <= a_lin <= 4.0:
        return (a_lin, slope, 0.0)
    return None


def fetch_deribit_smiles(asset: str = "BTC", timeout: int = 30) -> tuple[str, dict]:
    """Devuelve (ts_deribit_iso, {T_years: {F, coef, k_min, k_max}})."""
    r = requests.get(
        "https://www.deribit.com/api/v2/public/get_book_summary_by_currency",
        params={"currency": asset.upper(), "kind": "option"},
        headers=HEADERS,
        timeout=timeout,
    )
    r.raise_for_status()
    now = datetime.now(timezone.utc)
    by_exp_strikes = defaultdict(lambda: defaultdict(list))
    by_exp_fwds = defaultdict(list)

    for o in r.json().get("result", []):
        parts = (o.get("instrument_name") or "").split("-")
        if len(parts) != 4:
            continue
        try:
            end = datetime.strptime(parts[1], "%d%b%y").replace(hour=8, tzinfo=timezone.utc)
            strike = float(parts[2])
        except ValueError:
            continue
        t_yr = (end - now).total_seconds() / SECONDS_PER_YEAR
        iv_pct = o.get("mark_iv")
        fwd = o.get("underlying_price")
        oi = o.get("open_interest") or 0
        bid = o.get("bid_price") or 0
        if t_yr <= 0 or not iv_pct or not fwd or not (5.0 <= iv_pct <= 500.0):
            continue
        if oi <= 0 and bid <= 0:
            continue
        by_exp_strikes[t_yr][strike].append(float(iv_pct) / 100.0)
        by_exp_fwds[t_yr].append(float(fwd))

    smiles = {}
    for t_yr, strike_map in by_exp_strikes.items():
        F = float(median(by_exp_fwds[t_yr]))
        width = max(4.0 * 0.6 * math.sqrt(t_yr), 0.05)
        pts = []
        for K, ivs in strike_map.items():
            k = math.log(K / F)
            if abs(k) < width:
                pts.append((k, float(median(ivs))))
        coef = fit_smile_safe(pts)
        if coef is not None:
            ks = [k for k, _ in pts]
            smiles[t_yr] = {"F": F, "coef": coef, "k_min": min(ks), "k_max": max(ks)}
    return now.isoformat(), smiles


def interpolate_smile(smiles: dict, T: float):
    """Interpola varianza total w(k,T)=sigma^2*T y log(F) entre vencimientos."""
    if not smiles or T <= 0:
        return None
    ts = sorted(smiles)
    if T <= ts[0]:
        s = smiles[ts[0]]
        return {**s, "t_lo": ts[0], "t_hi": ts[0], "extrapolated": T < ts[0]}
    if T >= ts[-1]:
        s = smiles[ts[-1]]
        return {**s, "t_lo": ts[-1], "t_hi": ts[-1], "extrapolated": T > ts[-1]}

    lo = max(t for t in ts if t <= T)
    hi = min(t for t in ts if t >= T)
    if lo == hi:
        s = smiles[lo]
        return {**s, "t_lo": lo, "t_hi": hi, "extrapolated": False}

    w_t = (T - lo) / (hi - lo)
    c_lo, c_hi = smiles[lo]["coef"], smiles[hi]["coef"]
    sig_est = max(0.5 * (c_lo[0] + c_hi[0]), 0.15)
    span = max(3.5 * sig_est * math.sqrt(T), 0.03)
    pts = []
    for i in range(-12, 13):
        k = i * span / 12.0
        s_lo = max(c_lo[0] + c_lo[1] * k + c_lo[2] * k * k, 0.05)
        s_hi = max(c_hi[0] + c_hi[1] * k + c_hi[2] * k * k, 0.05)
        tot_var = (1.0 - w_t) * (s_lo * s_lo * lo) + w_t * (s_hi * s_hi * hi)
        pts.append((k, math.sqrt(tot_var / T)))

    coef = fit_smile_safe(pts)
    if coef is None:
        return None
    F_interp = math.exp((1.0 - w_t) * math.log(smiles[lo]["F"]) + w_t * math.log(smiles[hi]["F"]))
    return {
        "F": F_interp,
        "coef": coef,
        "k_min": max(smiles[lo]["k_min"], smiles[hi]["k_min"]),
        "k_max": min(smiles[lo]["k_max"], smiles[hi]["k_max"]),
        "t_lo": lo,
        "t_hi": hi,
        "extrapolated": False,
    }


def prob_above(F: float, K: float, T: float, coef, k_bounds=None):
    """P(S_T > K) = N(d2) - sqrt(T) * phi(d2) * dsigma/dk (IV plana fuera de k_bounds)."""
    if F <= 0 or K <= 0 or T <= 0:
        return None
    a, b, c = coef
    k = math.log(K / F)
    k_eff = max(k_bounds[0], min(k_bounds[1], k)) if k_bounds else k
    sig_raw = a + b * k_eff + c * k_eff * k_eff
    if sig_raw <= 0.05:
        sig, dsig_dk = 0.05, 0.0
    elif k != k_eff:
        sig, dsig_dk = sig_raw, 0.0
    else:
        sig, dsig_dk = sig_raw, b + 2.0 * c * k_eff
    sd = sig * math.sqrt(T)
    d2 = (-k - 0.5 * sd * sd) / sd
    p = ND.cdf(d2) - math.sqrt(T) * ND.pdf(d2) * dsig_dk
    return min(0.999, max(0.001, p))


def prob_range(F: float, k_low: float, k_high: float, T: float, coef, k_bounds=None):
    p_lo = prob_above(F, k_low, T, coef, k_bounds)
    p_hi = prob_above(F, k_high, T, coef, k_bounds)
    if p_lo is None or p_hi is None or p_hi > p_lo + 1e-4:
        return None
    return max(0.001, p_lo - p_hi)


def one_touch_up(F: float, H: float, sigma: float, T: float) -> float:
    if F >= H:
        return 1.0
    if T <= 0 or sigma <= 0:
        return 0.0
    vol_sqrt_t = sigma * math.sqrt(T)
    d1 = (math.log(F / H) + 0.5 * (sigma ** 2) * T) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    return min(1.0, max(0.0, ND.cdf(d2) + (F / H) * ND.cdf(d1)))


def one_touch_down(F: float, L: float, sigma: float, T: float) -> float:
    if F <= L:
        return 1.0
    if T <= 0 or sigma <= 0:
        return 0.0
    vol_sqrt_t = sigma * math.sqrt(T)
    d1 = (math.log(F / L) + 0.5 * (sigma ** 2) * T) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    return min(1.0, max(0.0, ND.cdf(-d2) + (F / L) * ND.cdf(-d1)))


def check_cluster_monotonicity(above_probs: list[tuple[float, float]]) -> bool:
    ordered = sorted(above_probs, key=lambda x: x[0])
    return all(not (k2 > k1 and p2 > p1 + 1e-4) for (k1, p1), (k2, p2) in zip(ordered, ordered[1:]))


def effective_buy_price(price: float, fee_rate: float = 0.01) -> float:
    """Coste efectivo por acción con fee taker: p + rate * p * (1 - p)."""
    return price + fee_rate * price * (1.0 - price)


def vwap_buy_from_asks(asks, max_usd: float, max_slip: float = 0.01,
                       depth_cap_frac: float = 0.25, fee_rate: float = 0.01):
    if not asks:
        return None
    book = sorted(
        ((float(p), float(s)) for p, s in asks if float(s) > 0 and 0.0 < float(p) < 1.0),
        key=lambda x: x[0],
    )
    if not book:
        return None
    best_ask = book[0][0]
    limit_p = best_ask + max_slip
    depth_1c = sum(p * s for p, s in book if p <= limit_p)
    max_fillable = min(max_usd, depth_1c * depth_cap_frac)
    if max_fillable <= 0:
        return None

    spent, shares = 0.0, 0.0
    for p, s in book:
        if p > limit_p or spent >= max_fillable:
            break
        take = min(p * s * depth_cap_frac, max_fillable - spent)
        if take > 0:
            spent += take
            shares += take / p
    if shares <= 0:
        return None
    vwap_raw = spent / shares
    return {
        "best_ask": best_ask,
        "vwap_raw": vwap_raw,
        "eff_price": effective_buy_price(vwap_raw, fee_rate),
        "depth_1c_usd": depth_1c,
        "max_fillable_usd": max_fillable,
    }


def quantile_scenarios(F: float, T: float, coef, k_bounds=None, n: int = 400):
    sd = max(coef[0], 0.05) * math.sqrt(T)
    lo_base, hi_base = F * math.exp(-8.0 * sd), F * math.exp(8.0 * sd)
    out = []
    for i in range(n):
        q = 1.0 - (i + 0.5) / n
        lo, hi = lo_base, hi_base
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if prob_above(F, mid, T, coef, k_bounds) > q:
                lo = mid
            else:
                hi = mid
        out.append(0.5 * (lo + hi))
    return out


def joint_kelly(bets, scenarios, fraction: float = 0.10, block_cap: float = 0.08):
    if not bets or not scenarios:
        return []
    R = [[(1.0 / p if wins(s) else 0.0) - 1.0 for p, wins in bets] for s in scenarios]
    f = [0.0] * len(bets)
    wealth = [1.0] * len(R)
    for step in (0.05, 0.01, 0.002, 0.0005):
        improved = True
        while improved:
            improved = False
            best = sum(math.log(w) for w in wealth)
            for i in range(len(f)):
                for d in (step, -step):
                    if f[i] + d < 0 or sum(f) + d > 0.95:
                        continue
                    new_w = [w + d * r[i] for w, r in zip(wealth, R)]
                    if min(new_w) <= 1e-6:
                        continue
                    val = sum(math.log(w) for w in new_w)
                    if val > best + 1e-9:
                        f[i] += d
                        wealth = new_w
                        best = val
                        improved = True
                        break
    f = [x * fraction for x in f]
    tot = sum(f)
    if tot > block_cap and tot > 0:
        f = [x * (block_cap / tot) for x in f]
    return f


def size_cluster(
    bets_meta: list[dict],
    scenarios: list[float],
    bankroll: float,
    open_exposure_total: float,
    open_exposure_by_day: dict,
    traded_market_ids: set,
    fraction: float = 0.10,
    block_cap: float = 0.08,
    day_cap: float = 0.12,
    portfolio_cap: float = 0.25,
    min_stake_usd: float = 1.0,
):
    if bankroll <= 0 or not bets_meta:
        return []
    ordered = sorted(bets_meta, key=lambda b: b.get("edge_net", 0.0), reverse=True)
    seen, clean = set(), []
    for b in ordered:
        mid = str(b["market_id"])
        if mid in traded_market_ids or mid in seen:
            continue
        seen.add(mid)
        clean.append(b)
    if not clean:
        return []

    fracs = joint_kelly(
        [(b["eff_price"], b["wins_fn"]) for b in clean],
        scenarios,
        fraction=fraction,
        block_cap=block_cap,
    )
    stakes = [min(bankroll * x, b["max_fillable_usd"]) for x, b in zip(fracs, clean)]

    day_key = clean[0]["expiry_date_utc"]
    avail_day = max(0.0, bankroll * day_cap - open_exposure_by_day.get(day_key, 0.0))
    avail_port = max(0.0, bankroll * portfolio_cap - open_exposure_total)
    avail_cash = max(0.0, bankroll - open_exposure_total)
    budget = min(avail_day, avail_port, avail_cash)

    tot = sum(stakes)
    if tot > budget and tot > 0:
        stakes = [s * (budget / tot) for s in stakes]

    return [
        {**b, "stake_usd": round(s, 2), "shares": s / b["eff_price"]}
        for b, s in zip(clean, stakes)
        if s >= min_stake_usd
    ]


def _selftest():
    assert expiry_12et_utc("2026-12-26").hour == 17
    assert expiry_12et_utc("2027-03-14").hour == 16
    assert expiry_12et_utc("2027-11-07").hour == 17
    pts = [(-0.10, 0.58), (-0.05, 0.5375), (0.0, 0.50), (0.05, 0.4675), (0.10, 0.44)]
    coef = fit_smile_safe(pts)
    assert coef is not None and check_cluster_monotonicity(
        [(k, prob_above(100, k, 5 / 8760, coef, (-0.1, 0.1))) for k in (95, 98, 100, 102, 105)]
    )
    v = vwap_buy_from_asks([(0.70, 50), (0.71, 100)], max_usd=50, fee_rate=0.01)
    assert abs(v["max_fillable_usd"] - 26.5) < 1e-9
    scen = quantile_scenarios(100, 5 / 8760, coef, (-0.1, 0.1), n=200)
    jk1 = joint_kelly([(0.40, lambda s: s > 100)], scen)
    jk2 = joint_kelly([(0.40, lambda s: s > 100)] * 2, scen)
    assert abs(jk1[0] - sum(jk2)) < 0.005
    print("crypto_iv_v2 selftest OK")


if __name__ == "__main__":
    _selftest()