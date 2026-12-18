"""ساخت پایگاه داده تمیز و پانل‌های ماهانه (شمسی) و هفتگی از داده‌های اسکرپ‌شده.
خروجی: data/clean/*.csv  و  data/iran_mci.sqlite
اجرا: python -m mci.build
"""
import os, json, re, sqlite3
import numpy as np, pandas as pd, jdatetime
from scrapers.common import CLEAN, RAW, ROOT, log, write_status
from .bonds import compute_ytms, aggregate_rates, ytm_coupon

def jkey(ts):
    d = jdatetime.date.fromgregorian(date=pd.Timestamp(ts).date()); return d.year, d.month

def jstart(y, m):
    return pd.Timestamp(jdatetime.date(int(y), int(m), 1).togregorian())

def add_jmonth(df, col="date"):
    k = [jkey(x) for x in df[col]]
    df["jyear"] = [a for a, b in k]; df["jmonth"] = [b for a, b in k]
    return df

def rd(name, **kw):
    p = os.path.join(CLEAN, name)
    return pd.read_csv(p, **kw) if os.path.exists(p) else None

# ---------------- اوراق ----------------
def build_coupons():
    rh = json.load(open(os.path.join(RAW, "tsetmc", "rahavard_ytm.json"), encoding="utf8"))
    inst = pd.read_csv(os.path.join(CLEAN, "bonds_instruments.csv")).set_index("symbol")
    cp = {}
    for k, v in rh.items():
        if not v.get("time") or not v.get("price") or k not in inst.index: continue
        t = pd.Timestamp(v["time"][:10]) + pd.Timedelta(days=1)
        best = (9, None)
        for c in np.arange(0.10, 0.355, 0.0025):
            y = ytm_coupon(v["price"], t, inst.loc[k, "maturity"], c, v.get("interval") or 6, True)
            if np.isfinite(y) and abs(y - v["ytm"]) < best[0]: best = (abs(y - v["ytm"]), round(float(c), 4))
        if best[1] and best[0] < 0.01:
            cp[k] = {"coupon": best[1], "interval": v.get("interval") or 6, "clean": True,
                     "source": "implied_rahavard", "fit_err": best[0], "rahavard_ytm": v["ytm"]}
    # اراد سررسیدشده: کوپن نزدیک‌ترین نماد (از نظر شماره) — «فرضی»
    known = {int(re.sub(r"\D", "", k) or 0): v["coupon"] for k, v in cp.items()}
    for s in inst[inst.type == "arad"].index:
        if s in cp: continue
        n = int(re.sub(r"\D", "", s) or 0)
        if known:
            nn = min(known, key=lambda x: abs(x - n))
            cp[s] = {"coupon": known[nn], "interval": 6, "clean": True, "source": f"inferred_from_اراد{nn}"}
    pd.DataFrame([{"symbol": k, **v} for k, v in cp.items()]).to_csv(os.path.join(CLEAN, "arad_coupons.csv"), index=False)
    return cp

def build_bonds():
    daily = pd.read_csv(os.path.join(CLEAN, "bonds_daily.csv"))
    inst = pd.read_csv(os.path.join(CLEAN, "bonds_instruments.csv"))
    cp = build_coupons()
    y = compute_ytms(daily, inst, cp)
    # کنترل کیفیت: بازده‌ای که در همان روز با میانهٔ هم‌نوعان فاصلهٔ زیادی دارد (مثلاً اخزا۱۰۵ با بازده حدود ۱۰ درصد
    # در حالی که بقیه حدود ۳۵ درصدند) پرت شمرده و از نرخ‌های مرجع و منحنی حذف می‌شود.
    med = y.groupby(["date", "type"]).ytm.transform("median")
    mad = (y.ytm - med).abs().groupby([y.date, y.type]).transform("median")
    cnt = y.groupby(["date", "type"]).ytm.transform("size")
    y["outlier"] = (cnt >= 4) & ((y.ytm - med).abs() > np.maximum(0.08, 6 * mad))
    write_status("bond_outliers", True, f"{int(y.outlier.sum())} مشاهدهٔ روزانهٔ پرت از {len(y)} (نمادها: {', '.join(y[y.outlier].symbol.value_counts().head(8).index)})")
    y.drop(columns=["settle"]).to_csv(os.path.join(CLEAN, "bond_ytm_daily.csv"), index=False)
    y = y[~y.outlier].copy()
    agg_all = aggregate_rates(y)
    known = y[(y.type == "akhza") | (y.coupon_source == "implied_rahavard")]
    agg_known = aggregate_rates(known).add_suffix("_known")
    agg = agg_all.join(agg_known, how="outer")
    agg.index.name = "date"
    agg.to_csv(os.path.join(CLEAN, "rates_daily.csv"))
    write_status("bond_yields", True, f"YTM روزانه برای {y.symbol.nunique()} نماد؛ اخزا {y[y.type=='akhza'].date.min().date()}→، "
                 f"اراد {y[y.type=='arad'].date.min().date()}→ ؛ {sum(1 for v in cp.values() if v['source']=='implied_rahavard')} کوپن ضمنی از ره‌آورد")
    return y, agg

# ---------------- تورم و CPI ----------------
def build_cpi():
    """سری CPI فقط از گزارش‌های ماهانه بانک مرکزی (پیوند زنجیره‌ای به پایه ۱۴۰۰؛ scrapers/parse_cpi_v2.py)."""
    c = rd("cbi_cpi_monthly.csv")
    keep = ["jyear", "jmonth", "cpi_index", "src_base", "cpi_mom", "cpi_p2p", "cpi_12m", "pub_mom", "pub_p2p", "pub_infl_12m",
            "report_base_year", "link_month", "link_note", "missing"]
    c = c[[k for k in keep if k in c]].rename(columns={"missing": "cpi_missing"})
    return c

def monthly_from_daily(df, col, how="mean", name=None):
    d = df[["date", col]].dropna().copy(); d["date"] = pd.to_datetime(d["date"])
    d = add_jmonth(d)
    g = d.groupby(["jyear", "jmonth"])[col]
    out = (g.mean() if how == "mean" else g.last()).rename(name or col).reset_index()
    return out

def build_panels():
    y, rates = build_bonds()
    rates = rates.reset_index()
    cpi = build_cpi()
    P = cpi.copy()
    # نرخ‌ها (ماهانه: میانگین روزانه)
    for c in [c for c in rates.columns if c != "date" and ("_y1" in c or "wavg" in c or "avg_equal" in c or c.endswith(("_short", "_long")))]:
        P = P.merge(monthly_from_daily(rates, c), on=["jyear", "jmonth"], how="outer")
    # نرخ یکساله ماهانه از ادغام همه معاملات ماه (پوشش بهتر وقتی اوراقی دقیقاً نزدیک ۳۶۵ روز معامله نشده)
    from .bonds import interp_1y
    yy = add_jmonth(y.assign(date=pd.to_datetime(y.date)).copy())
    pooled = []
    for (a, b, t, sym), g in yy.groupby(["jyear", "jmonth", "type", "symbol"]):
        w = g.value.clip(lower=1)
        pooled.append({"jyear": a, "jmonth": b, "type": t, "known": (t == "akhza") or (g.coupon_source.iloc[0] == "implied_rahavard"),
                       "ytm": np.average(g.ytm, weights=w), "days": np.average(g.days, weights=w), "value": float(g.value.sum())})
    pooled = pd.DataFrame(pooled)
    for suffix, sub in [("", pooled), ("_known", pooled[pooled.known])]:
        m1 = sub.groupby(["jyear", "jmonth", "type"]).apply(lambda g: interp_1y(g, 365, 240)).rename("v").reset_index()
        m1 = m1.pivot_table(index=["jyear", "jmonth"], columns="type", values="v").reset_index()
        m1 = m1.rename(columns={"akhza": "akhza_y1" + suffix + "_tmp", "arad": "arad_y1" + suffix + "_tmp"})
        P = P.merge(m1, on=["jyear", "jmonth"], how="left")
        for t in ["akhza", "arad"]:
            c = f"{t}_y1{suffix}"
            if c + "_tmp" in P:
                P[c + "_dailyavg"] = P[c]; P[c] = P[c + "_tmp"].combine_first(P[c]); P = P.drop(columns=[c + "_tmp"])
    # پر کردن خلأهای نرخ یکساله (ماه‌هایی که ورقه‌ای در دو طرف ۳۶۵ روز معامله نشده): برازش NSS روی همه معاملات ماه
    # (یا خط رگرسیونی وزنی وقتی کمتر از ۴ نماد) و ارزیابی در ۳۶۵ روز؛ روش هر ماه در ستون *_method ثبت می‌شود.
    def fill_1y(g):
        g = g.dropna(subset=["ytm"]); g = g[(g.days > 20)]
        # فقط وقتی نزدیک‌ترین سررسید معامله‌شده حداکثر ۹ ماه با افق یکساله فاصله دارد (برون‌یابی محدود)
        if len(g) < 2 or (g.days - 365).abs().min() > 274: return np.nan
        t = g.days.values / 365.0; yv = g.ytm.values
        if len(g) >= 4:
            p = fit_nss(t, yv)
            if p is not None:
                v = float(nss(1.0, *p))
                if np.isfinite(v) and yv.min() - 0.05 <= v <= yv.max() + 0.05: return v
        b = np.polyfit(t, yv, 1); v = float(np.polyval(b, 1.0))
        return float(np.clip(v, yv.min(), yv.max()))
    from .bonds import fit_nss, nss
    # اراد: بازده‌ها پراکندگی زیادی دارند (کوپن‌های فرضی)؛ نرخ یکساله از منحنی NSS برازش‌شده بر همهٔ ارادهای معامله‌شدهٔ ماه
    # (وزن: جذر ارزش معاملات) در ۳۶۵ روز خوانده می‌شود؛ درون‌یابی دونقطه‌ای فقط وقتی کمتر از ۴ نماد باشد.
    for suffix, sub in [("", pooled), ("_known", pooled[pooled.known])]:
        c = f"arad_y1{suffix}"
        if c not in P: continue
        for (a, b), g in sub[sub.type == "arad"].groupby(["jyear", "jmonth"]):
            g = g.dropna(subset=["ytm"]); g = g[g.days > 20]
            if len(g) < 4 or (g.days - 365).abs().min() > 274: continue
            pv = fit_nss(g.days.values / 365.0, g.ytm.values, np.sqrt(g.value.clip(lower=1).values))
            if pv is None: continue
            v = float(nss(1.0, *pv))
            if np.isfinite(v) and g.ytm.min() <= v <= g.ytm.max():
                P.loc[(P.jyear == a) & (P.jmonth == b), c] = v
    GAP_REPORT = {}
    for suffix, sub in [("", pooled), ("_known", pooled[pooled.known])]:
        for t in ["akhza", "arad"]:
            c = f"{t}_y1{suffix}"
            if c not in P: continue
            P[c + "_method"] = np.where(P[c].notna(), "interp", None)
            first = sub[sub.type == t][["jyear", "jmonth"]].min()
            before = int(P[c].isna().sum())
            for i in P.index[P[c].isna()]:
                a, b = P.at[i, "jyear"], P.at[i, "jmonth"]
                g = sub[(sub.jyear == a) & (sub.jmonth == b) & (sub.type == t)]
                if len(g):
                    v = fill_1y(g)
                    if np.isfinite(v): P.at[i, c] = v; P.at[i, c + "_method"] = "nss"
            GAP_REPORT[c] = (before, int(P[c].isna().sum()))
    # کوتاه‌مدت/بلندمدت اخزا: اگر در ماه هیچ اخزای ≤۶ماه (یا ≥۱٫۵سال) معامله نشده، از نزدیک‌ترین سررسیدها (≤۹ماه / ≥۱سال) استفاده می‌شود
    for col, cond in [("akhza_short", lambda g: g[g.days <= 270].nsmallest(2, "days")), ("akhza_long", lambda g: g[g.days >= 365].nlargest(2, "days"))]:
        if col not in P: continue
        P[col + "_method"] = np.where(P[col].notna(), "daily", None)
        for i in P.index[P[col].isna()]:
            g = pooled[(pooled.jyear == P.at[i, "jyear"]) & (pooled.jmonth == P.at[i, "jmonth"]) & (pooled.type == "akhza")]
            s = cond(g)
            if len(s): P.at[i, col] = s.ytm.mean(); P.at[i, col + "_method"] = "nearest"
    import json as _json
    _json.dump(GAP_REPORT, open(os.path.join(CLEAN, "rate_gap_report.json"), "w"))
    pol = rd("cbi_policy_rates.csv")
    if pol is not None:
        for c in ["interbank", "repo_min", "corridor_ceiling", "corridor_floor"]:
            P = P.merge(monthly_from_daily(pol, c), on=["jyear", "jmonth"], how="outer")
    # ارز، طلا، بورس
    for k, f in [("usd_free", "tgju_usd_free.csv"), ("usd_nima", "tgju_usd_nima_sell.csv"), ("usd_sana", "tgju_usd_sana_sell.csv"),
                 ("coin", "tgju_coin_emami.csv"), ("ounce", "tgju_gold_ounce.csv"), ("gold18", "tgju_gold18_gram.csv")]:
        d = rd(f)
        if d is not None:
            d = d.rename(columns={"close": k})
            P = P.merge(monthly_from_daily(d, k), on=["jyear", "jmonth"], how="outer")
            P = P.merge(monthly_from_daily(d, k, "last", k + "_eom"), on=["jyear", "jmonth"], how="outer")
    t = rd("tedpix.csv")
    if t is not None:
        P = P.merge(monthly_from_daily(t.rename(columns={"close": "tedpix"}), "tedpix", "last"), on=["jyear", "jmonth"], how="outer")
    # CPI آمریکا (ماه میلادی → ماه شمسی که بیشترین هم‌پوشانی را دارد: میانه ماه شمسی)
    us = rd("us_cpi.csv", parse_dates=["date"])
    # پول و اعتبار
    mon = rd("cbi_monetary_monthly.csv")
    if mon is not None:
        mon = mon.drop_duplicates(["jyear", "jmonth"], keep="last")
        P = P.merge(mon[["jyear", "jmonth", "m2"] + [c for c in ["base", "credit"] if c in mon]], on=["jyear", "jmonth"], how="outer")
    P = P.dropna(subset=["jyear"]).copy()
    P["jyear"] = P.jyear.astype(int); P["jmonth"] = P.jmonth.astype(int)
    P = P.drop_duplicates(["jyear", "jmonth"]).sort_values(["jyear", "jmonth"])
    P["date"] = [jstart(a, b) for a, b in zip(P.jyear, P.jmonth)]
    if us is not None:
        mid = P.date + pd.Timedelta(days=14)
        usm = us.set_index(us.date.dt.to_period("M"))["us_cpi"]
        P["us_cpi"] = [usm.get(pd.Period(x, "M"), np.nan) for x in mid]
    gdp = rd("gdp_nonoil_quarterly.csv")
    if gdp is not None:
        P["q"] = (P.jmonth - 1) // 3 + 1
        P = P.merge(gdp[["jyear", "q", "gdp_nonoil", "growth_yoy"]].rename(columns={"growth_yoy": "gdp_nonoil_growth"}),
                    on=["jyear", "q"], how="left")
    P["jlabel"] = [f"{a}/{b:02d}" for a, b in zip(P.jyear, P.jmonth)]
    P = P[(P.jyear >= 1385) & (P.date <= pd.Timestamp.today())]
    P.to_csv(os.path.join(CLEAN, "panel_monthly.csv"), index=False)
    # پانل هفتگی (جمعه‌ها)
    W = {}
    for c in [c for c in rates.columns if c != "date" and ("_y1" in c or "wavg" in c or "avg_equal" in c or c.endswith(("_short", "_long")))]:
        s = rates.set_index(pd.to_datetime(rates["date"]))[c]; W[c] = s.resample("W-FRI").mean()
    for k, f in [("usd_free", "tgju_usd_free.csv"), ("usd_nima", "tgju_usd_nima_sell.csv"), ("coin", "tgju_coin_emami.csv"), ("ounce", "tgju_gold_ounce.csv")]:
        d = rd(f, parse_dates=["date"])
        if d is not None: W[k] = d.set_index("date")["close"].resample("W-FRI").last()
    if t is not None:
        W["tedpix"] = t.assign(date=pd.to_datetime(t.date)).set_index("date")["close"].resample("W-FRI").last()
    if pol is not None:
        pp = pol.assign(date=pd.to_datetime(pol.date)).set_index("date")
        for c in ["interbank", "repo_min", "corridor_ceiling", "corridor_floor"]: W[c] = pp[c].resample("W-FRI").last()
    Wd = pd.DataFrame(W); Wd.index.name = "date"
    Wd = Wd[Wd.index >= "2011-01-01"]
    Wd.to_csv(os.path.join(CLEAN, "panel_weekly.csv"))
    # SQLite
    con = sqlite3.connect(os.path.join(ROOT, "data", "iran_mci.sqlite"))
    for f in sorted(os.listdir(CLEAN)):
        if f.endswith(".csv"):
            try: pd.read_csv(os.path.join(CLEAN, f)).to_sql(f[:-4], con, if_exists="replace", index=False)
            except Exception as e: log.warning("sqlite %s: %s", f, e)
    con.close()
    write_status("panel", True, f"پانل ماهانه {len(P)} ماه ({P.jlabel.iloc[0]}→{P.jlabel.iloc[-1]})، پانل هفتگی {len(Wd)} هفته")
    return P, Wd

if __name__ == "__main__":
    P, W = build_panels()
    print(P.tail(3).T.to_string())
