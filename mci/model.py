"""هسته محاسباتی شاخص شرایط پولی (MCI) و شاخص شرایط مالی (FCI) ایران.

قرارداد علامت: مقدار مثبت هر جزء و شاخص = «انقباضی»؛ منفی = «انبساطی».
  جزء ۱: شکاف نرخ بهره حقیقی  r = ln(1+i) − ln(1+πᵉ)  نسبت به r* (یا روند)
  جزء ۲: تقویت حقیقی ریال  = −(q − روند q)،  q = ln(S·P*/P)
  جزء ۳: −(رشد حقیقی نقدینگی − روند آن)
"""
import numpy as np, pandas as pd
import jdatetime

COMP_NAMES = {"c_rate": "شکاف نرخ بهره حقیقی", "c_rer": "تقویت یا تضعیف نرخ ارز حقیقی", "c_m2": "انبساط یا انقباض حقیقی نقدینگی"}
FCI_NAMES = {"f_spread": "اسپرد سررسید اخزا (بلند − کوتاه)", "f_stock": "منفی بازده حقیقی بورس", "f_bubble": "منفی حباب سکه",
             "f_credit": "منفی شکاف رشد حقیقی تسهیلات (بدهی بخش غیردولتی)"}

RATE_OPTIONS = {
    "akhza_y1": "اخزای یکساله (درون‌یابی در ۳۶۵ روز)",
    "arad_y1": "اراد یکساله (درون‌یابی در ۳۶۵ روز)",
    "akhza_wavg_value": "میانگین وزنی همه اخزاها — وزن: ارزش معاملات",
    "akhza_wavg_maturity": "میانگین وزنی همه اخزاها — وزن: مدت تا سررسید",
    "arad_wavg_value": "میانگین وزنی همه ارادها — وزن: ارزش معاملات",
    "arad_wavg_maturity": "میانگین وزنی همه ارادها — وزن: مدت تا سررسید",
    "interbank": "نرخ بازار بین بانکی",
}
INFL_OPTIONS = {
    "cbi_p2p": "تورم نقطه‌به‌نقطه — بانک مرکزی (ماهانه)",
    "ann3m": "تورم ماهانه سالانه‌شده — میانگین متحرک ۳ماهه",
    "fx_implied": "تورم ضمنی نرخ ارز بازار آزاد",
    "cbi_12m": "تورم دوازده‌ماهه (میانگین ۱۲ ماه) — بانک مرکزی",
}

def jl(ts):
    d = jdatetime.date.fromgregorian(date=pd.Timestamp(ts).date()); return f"{d.year}/{d.month:02d}"

def hp_trend(s, lam=14400):
    from statsmodels.tsa.filters.hp_filter import hpfilter
    x = s.dropna()
    if len(x) < 24: return s * np.nan
    _, tr = hpfilter(x, lamb=lam)
    return tr.reindex(s.index)

def onesided_trend(s, win=36):
    return s.rolling(win, min_periods=max(12, win // 3)).mean()

def trend(s, method, lam=14400, win=36):
    return hp_trend(s, lam) if method == "hp" else onesided_trend(s, win)

def zscore(s):
    return (s - s.mean()) / s.std(ddof=0)

def inflation_measure(P, kind, fx_window=1, fx_smooth=1):
    """تورم انتظاری (٪ سالانه) بر اساس انتخاب کاربر."""
    if kind == "cbi_p2p":
        return P["cpi_p2p"]          # بازمحاسبه از شاخص یکپارچه بانک مرکزی (پایه ۱۴۰۰)
    if kind == "ann3m":
        # میانگین تورم ماهانه سه ماه اخیر، سالانه‌شده: (1 + میانگین)^12 − 1
        m = P["cpi_mom"] / 100.0
        return ((1 + m.rolling(3).mean()) ** 12 - 1) * 100
    if kind == "fx_implied":
        S = P["usd_free"]
        k = max(1, int(fx_window))
        v = ((S / S.shift(k)) ** (12.0 / k) - 1) * 100
        return v.rolling(int(fx_smooth), min_periods=1).mean() if fx_smooth > 1 else v
    if kind == "cbi_12m":
        return P["cpi_12m"]
    raise ValueError(kind)

def fx_composite(P, w_free=0.6, col_free="usd_free", col_off="usd_nima"):
    f = np.log(P[col_free]); o = np.log(P[col_off])
    comp = np.where(o.notna(), w_free * f + (1 - w_free) * o, f)
    return pd.Series(comp, index=P.index)

def build_components(P, rate="akhza_y1", infl="cbi_p2p", rstar=0.0, rate_gap="fixed", trend_method="hp",
                     w_free=0.6, fx_window=1, fx_smooth=1, hp_lambda=14400, trend_win=36, rer_mode="gap"):
    D = pd.DataFrame(index=P.index)
    D["date"] = P["date"]; D["jlabel"] = P["jlabel"]
    i = P[rate] / (100.0 if rate == "interbank" else 1.0)
    pe = inflation_measure(P, infl, fx_window, fx_smooth) / 100.0
    D["i_nominal"] = i * 100; D["pi_e"] = pe * 100
    D["real_rate"] = (np.log1p(i) - np.log1p(pe)) * 100
    if rate_gap == "fixed":
        D["real_rate_gap"] = D["real_rate"] - rstar
    else:
        D["real_rate_gap"] = D["real_rate"] - trend(D["real_rate"], trend_method, hp_lambda, trend_win)
    # نرخ ارز حقیقی
    lnS = fx_composite(P, w_free)
    D["fx_composite"] = np.exp(lnS)
    us = P["us_cpi"].ffill(limit=3)
    D["q"] = lnS + np.log(us) - np.log(P["cpi_index"])
    if rer_mode == "gap":
        D["rer_gap"] = -(D["q"] - trend(D["q"], trend_method, hp_lambda, trend_win)) * 100
    else:  # تغییر ۱۲ماهه
        D["rer_gap"] = -(D["q"] - D["q"].shift(12)) * 100
    # رشد حقیقی نقدینگی
    p2p_all = P["cpi_p2p"] / 100.0
    D["m2_growth"] = np.log(P["m2"] / P["m2"].shift(12)) * 100
    D["real_m2_growth"] = D["m2_growth"] - np.log1p(p2p_all) * 100
    D["m2_gap"] = D["real_m2_growth"] - trend(D["real_m2_growth"], trend_method, hp_lambda, trend_win)
    D["c_rate"] = D["real_rate_gap"]; D["c_rer"] = D["rer_gap"]; D["c_m2"] = -D["m2_gap"]
    # اجزای FCI
    if "akhza_long" in P and "akhza_short" in P:
        D["f_spread"] = (P["akhza_long"] - P["akhza_short"]) * 100
    D["stock_real_ret"] = (np.log(P["tedpix"] / P["tedpix"].shift(12)) - np.log1p(p2p_all)) * 100
    D["f_stock"] = -D["stock_real_ret"]
    intrinsic = P["ounce"] / 31.1035 * 7.3224 * 0.9 * P["usd_free"]
    D["coin_bubble"] = (P["coin"] / intrinsic - 1) * 100
    D["f_bubble"] = -D["coin_bubble"]
    if "credit" in P:
        D["real_credit_growth"] = (np.log(P["credit"] / P["credit"].shift(12)) - np.log1p(p2p_all)) * 100
        D["f_credit"] = -(D["real_credit_growth"] - trend(D["real_credit_growth"], trend_method, hp_lambda, trend_win))
    return D

def standardize(D, cols, start=None, end=None):
    Z = pd.DataFrame(index=D.index)
    for c in cols:
        if c not in D: continue
        s = D[c]
        base = s[(D.date >= start) if start is not None else slice(None)] if start is not None else s
        if end is not None: base = base[D.date <= end]
        Z[c] = (s - base.mean()) / base.std(ddof=0)
    return Z

def combine(Z, weights, min_comp=2):
    """MCI = Σ wᵢ zᵢ / Σ|wᵢ| روی اجزای موجود (در صورت نبود یک جزء، وزن‌ها بازنرمال می‌شوند)."""
    cols = [c for c in weights if c in Z]
    W = pd.DataFrame({c: np.where(Z[c].notna(), weights[c], np.nan) for c in cols}, index=Z.index)
    num = (Z[cols] * W).sum(axis=1, min_count=1)
    den = W.abs().sum(axis=1, min_count=1)
    n = Z[cols].notna().sum(axis=1)
    out = num / den
    out[n < min_comp] = np.nan
    return out, n

def combine_tv(Z, Wt, min_comp=2):
    cols = [c for c in Wt.columns if c in Z]
    W = Wt[cols].where(Z[cols].notna())
    num = (Z[cols] * W).sum(axis=1, min_count=1); den = W.abs().sum(axis=1, min_count=1)
    out = num / den; out[Z[cols].notna().sum(axis=1) < min_comp] = np.nan
    return out

# ------------------- تخمین وزن‌ها -------------------
def _target(P, D, target, h):
    if target == "infl":
        pi = P["cpi_p2p"]
        return (pi.shift(-h) - pi)
    raise ValueError

def design(Z, cols, lags):
    X = pd.concat({f"{c}_L{l}": Z[c].shift(l) for c in cols for l in range(lags)}, axis=1)
    return X

def ols(y, X):
    import statsmodels.api as sm
    df = pd.concat([y.rename("y"), X], axis=1).dropna()
    if len(df) < X.shape[1] + 12: return None, df
    m = sm.OLS(df["y"], sm.add_constant(df.drop(columns="y"))).fit(cov_type="HAC", cov_kwds={"maxlags": 6})
    return m, df

def weights_from_beta(beta, nonneg="abs"):
    """nonneg: 'abs' (پیش‌فرض) = وزن ∝ |β| با علامت نظری تحمیلی؛ True/'clip' = وزن‌های با علامت خلاف نظریه صفر؛ False/'raw' = −β خام."""
    w = {k: -v for k, v in beta.items()}
    if nonneg == "abs": w = {k: abs(v) for k, v in w.items()}
    elif nonneg in (True, "clip"): w = {k: max(v, 0.0) for k, v in w.items()}
    s = sum(abs(v) for v in w.values())
    if s == 0: return {k: 1.0 / len(w) for k in w}
    return {k: v / s for k, v in w.items()}

def estimate_ols_infl(P, Z, cols, h=12, lags=3, nonneg=False):
    y = _target(P, None, "infl", h)
    X = design(Z, cols, lags)
    m, df = ols(y, X)
    if m is None: return None
    beta = {c: sum(m.params.get(f"{c}_L{l}", 0) for l in range(lags)) for c in cols}
    return {"weights": weights_from_beta(beta, nonneg), "beta": beta, "model": m, "nobs": int(m.nobs),
            "r2": m.rsquared, "desc": f"OLS: π(t+{h})−π(t) روی {lags} وقفه از اجزا (HAC)", "data": df}

def estimate_var(P, Z, cols, h=12, maxlags=4, nonneg=False):
    from statsmodels.tsa.api import VAR
    df = pd.concat([Z[cols], P["cpi_p2p"].rename("pi")], axis=1).dropna()
    df["pi"] = df["pi"].diff()  # تغییر تورم (ایستایی)
    df = df.dropna()
    if len(df) < 40: return None
    try:
        res = VAR(df).fit(maxlags=maxlags, ic="aic")
        if res.k_ar == 0: res = VAR(df).fit(1)
        irf = res.irf(h)
        cum = irf.orth_cum_effects if True else irf.cum_effects
        k = list(df.columns).index("pi")
        beta = {c: cum[h, k, list(df.columns).index(c)] for c in cols}
    except Exception as e:
        return {"error": str(e)}
    return {"weights": weights_from_beta(beta, nonneg), "beta": beta, "model": res, "nobs": int(res.nobs),
            "desc": f"VAR({res.k_ar}) [اجزا + Δتورم]، اثر تجمعی تکانه متعامد (چولسکی) هر جزء بر تورم در افق {h} ماه", "irf": irf,
            "columns": list(df.columns)}

def estimate_is(P, Z, cols, lags=2, nonneg=False):
    """معادله IS: رشد سالانه تولید بدون نفت (فصلی) روی وقفه‌های میانگین فصلی اجزا."""
    import statsmodels.api as sm
    q = pd.concat([Z[cols], P[["jyear", "jmonth", "gdp_nonoil_growth"]]], axis=1)
    q["q"] = (q.jmonth - 1) // 3 + 1
    g = q.groupby(["jyear", "q"]).agg({**{c: "mean" for c in cols}, "gdp_nonoil_growth": "first"}).reset_index()
    X = pd.concat({f"{c}_L{l}": g[c].shift(l) for c in cols for l in range(1, lags + 1)}, axis=1)
    df = pd.concat([g["gdp_nonoil_growth"].rename("y"), g["gdp_nonoil_growth"].shift(1).rename("y_L1"), X], axis=1).dropna()
    if len(df) < X.shape[1] + 6: return None
    m = sm.OLS(df["y"], sm.add_constant(df.drop(columns="y"))).fit(cov_type="HAC", cov_kwds={"maxlags": 2})
    beta = {c: sum(m.params.get(f"{c}_L{l}", 0) for l in range(1, lags + 1)) for c in cols}
    return {"weights": weights_from_beta(beta, nonneg), "beta": beta, "model": m, "nobs": int(m.nobs), "r2": m.rsquared,
            "desc": f"IS: رشد تولید بدون نفت (فصلی) روی {lags} وقفه فصلی اجزا + وقفه رشد"}

def rolling_weights(P, Z, cols, h=12, lags=1, window=60, nonneg=False):
    """وزن‌های متغیر در زمان با رگرسیون پنجره غلتان (بلادرنگ: فقط اطلاعات تا t)."""
    import statsmodels.api as sm
    pi = P["cpi_p2p"]
    y = pi - pi.shift(h)                  # تغییر تورم تا t
    X = pd.concat({c: Z[c].shift(h) for c in cols}, axis=1)  # اجزا در t−h
    df = pd.concat([y.rename("y"), X], axis=1)
    out = pd.DataFrame(index=Z.index, columns=cols, dtype=float)
    idx = df.dropna().index
    for t_i, t in enumerate(idx):
        if t_i + 1 < window: continue
        sub = df.loc[idx[t_i + 1 - window]:t].dropna()
        try:
            m = sm.OLS(sub["y"], sm.add_constant(sub[cols])).fit()
            out.loc[t] = list(weights_from_beta({c: m.params[c] for c in cols}, nonneg).values())
        except Exception:
            pass
    return out.ffill()

def kalman_tvp_weights(P, Z, cols, h=12, q=0.002, nonneg=False):
    """TVP رگرسیون با ضرایب گام تصادفی (فیلتر کالمن): Δπ(t) = c + Σ βᵢ,t zᵢ(t−h) + e ,  βₜ = βₜ₋₁ + η."""
    pi = P["cpi_p2p"]
    y = (pi - pi.shift(h)).values
    X = np.column_stack([np.ones(len(Z))] + [Z[c].shift(h).values for c in cols])
    ok = ~np.isnan(y) & ~np.isnan(X).any(axis=1)
    k = X.shape[1]
    b = np.zeros(k); Pm = np.eye(k) * 10.0
    R = np.nanvar(y[ok]) * 0.5 if ok.sum() else 1.0
    Q = np.eye(k) * q * R
    B = np.full((len(y), k), np.nan)
    for t in range(len(y)):
        Pm = Pm + Q
        if ok[t]:
            x = X[t]; S = x @ Pm @ x + R; K = Pm @ x / S
            b = b + K * (y[t] - x @ b); Pm = Pm - np.outer(K, x) @ Pm
        if ok[:t + 1].sum() > 24: B[t] = b
    W = pd.DataFrame(index=Z.index, columns=cols, dtype=float)
    for t in range(len(y)):
        if not np.isnan(B[t]).any():
            W.iloc[t] = list(weights_from_beta({c: B[t, j + 1] for j, c in enumerate(cols)}, nonneg).values())
    return W.ffill(), pd.DataFrame(B[:, 1:], index=Z.index, columns=cols)

def bootstrap_bands(P, Z, cols, method, h=12, lags=3, B=200, block=12, nonneg=False, seed=0):
    """باند عدم قطعیت: بوت‌استرپ بلوکی متحرک روی نمونه تخمین → توزیع وزن‌ها → صدک‌های ۵ و ۹۵ شاخص."""
    rng = np.random.default_rng(seed)
    y = _target(P, None, "infl", h)
    X = design(Z, cols, lags)
    df = pd.concat([y.rename("y"), X], axis=1).dropna()
    if len(df) < 40: return None, None
    n = len(df); sims = []; wlist = []
    import statsmodels.api as sm
    for _ in range(B):
        starts = rng.integers(0, n - block, size=int(np.ceil(n / block)))
        ix = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
        sub = df.iloc[ix]
        try:
            m = sm.OLS(sub["y"], sm.add_constant(sub.drop(columns="y"))).fit()
        except Exception:
            continue
        beta = {c: sum(m.params.get(f"{c}_L{l}", 0) for l in range(lags)) for c in cols}
        w = weights_from_beta(beta, nonneg); wlist.append(w)
        sims.append(combine(Z, w)[0])
    S = pd.concat(sims, axis=1)
    return pd.DataFrame({"lo": S.quantile(0.05, axis=1), "hi": S.quantile(0.95, axis=1), "med": S.median(axis=1)}), pd.DataFrame(wlist)

def pca_weights(Z, cols):
    X = Z[cols].dropna()
    if len(X) < 24: return {c: 1 / len(cols) for c in cols}, np.nan
    C = np.cov(X.values.T); vals, vecs = np.linalg.eigh(C)
    v = vecs[:, -1]
    if v.sum() < 0: v = -v
    v = v / np.abs(v).sum()
    return dict(zip(cols, v)), vals[-1] / vals.sum()

def verdict(x, band=0.5):
    if pd.isna(x): return "نامعلوم"
    return "انقباضی" if x > band else ("انبساطی" if x < -band else "خنثی")

def predictive_power(P, mci, horizons=(3, 6, 9, 12)):
    import statsmodels.api as sm
    rows = []
    pi = P["cpi_p2p"]
    for h in horizons:
        y = pi.shift(-h) - pi
        df = pd.concat([y.rename("y"), mci.rename("x")], axis=1).dropna()
        if len(df) < 24: continue
        m = sm.OLS(df.y, sm.add_constant(df.x)).fit(cov_type="HAC", cov_kwds={"maxlags": h})
        rows.append({"افق (ماه)": h, "همبستگی": df.corr().iloc[0, 1], "شیب": m.params["x"], "آماره t (HAC)": m.tvalues["x"],
                     "R²": m.rsquared, "تعداد مشاهده": int(m.nobs)})
    return pd.DataFrame(rows)

# ------------------- هفتگی -------------------
def kalman_interpolate(monthly_dates, values, weekly_index, log=True):
    """درون‌یابی کالمن (مدل روند خطی محلی) یک سری ماهانه به هفتگی: مشاهده ماهانه در هفته پایان ماه، بقیه گمشده."""
    from statsmodels.tsa.statespace.structural import UnobservedComponents
    s = pd.Series(np.asarray(values, dtype=float), index=pd.to_datetime(np.asarray(monthly_dates))).dropna()
    if len(s) < 12: return pd.Series(np.nan, index=weekly_index)
    if log: s = np.log(s)
    y = pd.Series(np.nan, index=weekly_index)
    for d, v in s.items():
        pos = weekly_index.searchsorted(d + pd.Timedelta(days=29))
        if 0 <= pos < len(weekly_index): y.iloc[pos] = v
    first, last = y.first_valid_index(), y.last_valid_index()
    yy = y.loc[first:last]
    try:
        mod = UnobservedComponents(yy.values, level="local linear trend")
        res = mod.fit(disp=False, maxiter=200)
        sm_ = res.smoothed_state[0]
        out = pd.Series(sm_, index=yy.index)
    except Exception:
        out = yy.interpolate()
    out = out.reindex(weekly_index)
    return np.exp(out) if log else out
