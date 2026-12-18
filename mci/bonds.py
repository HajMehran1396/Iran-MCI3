"""محاسبه بازده تا سررسید (YTM) اوراق دولتی و ساخت نرخ‌های بهره مرجع + منحنی بازده نلسون-سیگل-سونسون."""
import numpy as np, pandas as pd
from scipy.optimize import brentq, least_squares

FACE = 1_000_000.0

def ytm_zero(price, days):
    """اخزا (بدون کوپن): YTM مؤثر سالانه = (1e6/P)^(365/days) − 1"""
    return (FACE / price) ** (365.0 / days) - 1.0

def coupon_schedule(settle, maturity, interval_m=6):
    """تاریخ‌های پرداخت کوپن از سررسید به عقب با فاصله interval_m ماه."""
    dates = []; d = pd.Timestamp(maturity); s = pd.Timestamp(settle)
    k = 0
    while True:
        cd = d - pd.DateOffset(months=interval_m * k)
        if cd <= s: last = cd; break
        dates.append(cd); k += 1
    return sorted(dates), last

def price_coupon(y, settle, maturity, c, interval_m=6, dirty_from_clean=True):
    """قیمت (تمیز) اراد با نرخ کوپن سالانه c و بازده مؤثر y. کوپن هر دوره = c × روزهای دوره / 365 × اسمی."""
    dates, last = coupon_schedule(settle, maturity, interval_m)
    s = pd.Timestamp(settle); pv = 0.0; prev = last
    for cd in dates:
        cf = c * (cd - prev).days / 365.0 * FACE
        if cd == dates[-1]: cf += FACE
        pv += cf / (1 + y) ** ((cd - s).days / 365.0)
        prev = cd
    accrued = c * (s - last).days / 365.0 * FACE
    return pv - accrued if dirty_from_clean else pv

def ytm_coupon(price, settle, maturity, c, interval_m=6, clean=True):
    f = lambda y: price_coupon(y, settle, maturity, c, interval_m, clean) - price
    try:
        return brentq(f, -0.5, 5.0, maxiter=200)
    except ValueError:
        return np.nan

def implied_coupon(price, settle, maturity, ytm_target, interval_m=6):
    """نرخ کوپنی که YTM محاسبه‌شده ما را با YTM اعلامی ره‌آورد یکسان می‌کند (شبکه ۰٫۲۵٪)."""
    best = (np.inf, None, None)
    for clean in (True, False):
        for c in np.arange(0.10, 0.355, 0.0025):
            y = ytm_coupon(price, settle, maturity, c, interval_m, clean)
            if np.isfinite(y) and abs(y - ytm_target) < best[0]:
                best = (abs(y - ytm_target), round(c, 4), clean)
    return best  # (خطا، کوپن، قیمت تمیز؟)

def compute_ytms(daily, inst, coupons, min_days=20, max_days=2000):
    """YTM روزانه هر نماد. coupons: dict symbol -> {coupon, clean, interval, source}"""
    d = daily.copy()
    d["date"] = pd.to_datetime(d["date"]); d["maturity"] = pd.to_datetime(d["maturity"])
    d["settle"] = d["date"] + pd.Timedelta(days=1)
    d["days"] = (d["maturity"] - d["settle"]).dt.days
    d = d[(d.days >= min_days) & (d.days <= max_days) & (d.close > 0)].copy()
    out = np.full(len(d), np.nan)
    for i, (t, sym, p, days, st, mat) in enumerate(zip(d.type, d.symbol, d.close, d.days, d.settle, d.maturity)):
        if t == "akhza":
            out[i] = ytm_zero(p, days)
        else:
            cp = coupons.get(sym)
            if cp and cp.get("coupon"):
                out[i] = ytm_coupon(p, st, mat, cp["coupon"], cp.get("interval", 6), cp.get("clean", True))
    d["ytm"] = out
    d["coupon"] = [coupons.get(s, {}).get("coupon") if t == "arad" else 0.0 for s, t in zip(d.symbol, d.type)]
    d["coupon_source"] = [coupons.get(s, {}).get("source") if t == "arad" else "zero-coupon" for s, t in zip(d.symbol, d.type)]
    d = d[np.isfinite(d.ytm) & (d.ytm > -0.2) & (d.ytm < 3.0)]
    d["mat_years"] = d.days / 365.0
    return d

def interp_1y(g, target=365, window=150):
    """نرخ یکساله در یک روز: درون‌یابی خطی YTM بین نزدیک‌ترین سررسیدهای دو طرف ۳۶۵ روز."""
    g = g.sort_values("days")
    lo = g[g.days <= target]; hi = g[g.days > target]
    if len(lo) and len(hi):
        a, b = lo.iloc[-1], hi.iloc[0]
        if b.days - a.days <= 2 * window + 200:
            w = (target - a.days) / (b.days - a.days)
            return a.ytm * (1 - w) + b.ytm * w
    near = g.iloc[(g.days - target).abs().argsort()[:1]]
    if len(near) and abs(near.days.iloc[0] - target) <= window:
        return near.ytm.iloc[0]
    return np.nan

def aggregate_rates(y):
    """سری‌های روزانه نرخ بهره مرجع از YTM نمادها."""
    rows = []
    for (date, typ), g in y.groupby(["date", "type"]):
        r = {"date": date, "type": typ, "n": len(g)}
        r["y1"] = interp_1y(g)
        v = g.value.clip(lower=0)
        r["wavg_value"] = np.average(g.ytm, weights=v) if v.sum() > 0 else np.nan
        r["wavg_maturity"] = np.average(g.ytm, weights=g.days)
        r["avg_equal"] = g.ytm.mean()
        r["value_total"] = v.sum()
        sh = g[g.days <= 180]; lg = g[g.days >= 540]
        r["short"] = sh.ytm.mean() if len(sh) else np.nan
        r["long"] = lg.ytm.mean() if len(lg) else np.nan
        rows.append(r)
    a = pd.DataFrame(rows)
    w = a.pivot(index="date", columns="type", values=["y1", "wavg_value", "wavg_maturity", "avg_equal", "n", "value_total", "short", "long"])
    w.columns = [f"{t}_{m}" for m, t in w.columns]
    return w.sort_index()

# ---------- Nelson-Siegel-Svensson ----------
def nss(t, b0, b1, b2, b3, l1, l2):
    t = np.maximum(np.asarray(t, float), 1e-6)
    x1, x2 = t / l1, t / l2
    f1 = (1 - np.exp(-x1)) / x1
    return b0 + b1 * f1 + b2 * (f1 - np.exp(-x1)) + b3 * ((1 - np.exp(-x2)) / x2 - np.exp(-x2))

def fit_nss(t, y, w=None):
    t = np.asarray(t, float); y = np.asarray(y, float)
    w = np.ones_like(y) if w is None else np.sqrt(np.asarray(w, float) / np.max(w))
    x0 = [y[-1] if len(y) else 0.3, y[0] - y[-1] if len(y) else 0, 0, 0, 1.0, 3.0]
    def res(p): return (nss(t, *p) - y) * w
    try:
        r = least_squares(res, x0, bounds=([-1, -2, -5, -5, 0.05, 0.5], [3, 2, 5, 5, 10, 30]))
        return r.x
    except Exception:
        return None
