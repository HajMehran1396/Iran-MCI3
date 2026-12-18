"""اسکرپرهای بازار و کلان:
  * tgju: دلار آزاد (price_dollar_rl)، دلار نیما/مرکز مبادله (nima_sell_usd, nima_buy_usd)، دلار بازار متشکل (ice_usd)،
          سکه امامی (sekee)، طلای ۱۸ عیار گرمی (geram18)، انس جهانی (ons) — برای حباب سکه.
  * TSETMC: شاخص کل بورس تهران (TEDPIX).
  * بانک مرکزی: نرخ بین‌بانکی، حداقل نرخ ریپو و کریدور (هفتگی) + نسخه‌های آرشیوی (Wayback).
  * BLS (و FRED به‌عنوان جایگزین): CPI آمریکا (CUSR0000SA0 = CPIAUCSL).
"""
import os, re, io, json, time, datetime as dt
import pandas as pd
from bs4 import BeautifulSoup
from .common import get, RAW, CLEAN, log, write_status, save_json, fa2en, to_float, session, HEADERS
import numpy as np
import jdatetime

def tgju_series(slug):
    r = get(f"https://api.tgju.org/v1/market/indicator/summary-table-data/{slug}", timeout=60)
    js = r.json(); save_json(js, os.path.join(RAW, "tgju", f"{slug}.json"))
    rows = []
    for x in js["data"]:
        rows.append({"date": x[6].replace("/", "-"), "jdate": x[7], "open": to_float(x[0]), "low": to_float(x[1]),
                     "high": to_float(x[2]), "close": to_float(x[3])})
    df = pd.DataFrame(rows); df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date").drop_duplicates("date")

TGJU = {"usd_free": "price_dollar_rl", "usd_nima_sell": "nima_sell_usd", "usd_nima_buy": "nima_buy_usd",
        "usd_ice": "ice_usd", "usd_sana_sell": "sana_sell_usd", "coin_emami": "sekee", "gold18_gram": "geram18", "gold_ounce": "ons"}

def run_tgju():
    os.makedirs(os.path.join(RAW, "tgju"), exist_ok=True)
    out = {}
    for k, slug in TGJU.items():
        try:
            df = tgju_series(slug); out[k] = df
            df.to_csv(os.path.join(CLEAN, f"tgju_{k}.csv"), index=False)
            log.info("tgju %s: %d rows %s..%s", k, len(df), df.date.min().date(), df.date.max().date())
        except Exception as e:
            log.warning("tgju %s failed: %s", k, e)
        time.sleep(0.5)
    write_status("tgju", bool(out), ", ".join(f"{k}: {len(v)} روز ({v.date.min().date()}→{v.date.max().date()})" for k, v in out.items()))
    return out

def run_tedpix():
    js = get("https://cdn.tsetmc.com/api/Index/GetIndexB2History/32097828799138957",
             headers={"Referer": "https://www.tsetmc.com/"}, timeout=60).json()
    save_json(js, os.path.join(RAW, "tsetmc", "tedpix.json"))
    df = pd.DataFrame([{"date": pd.Timestamp(str(x["dEven"])), "close": x["xNivInuClMresIbs"]} for x in js["indexB2"]])
    df = df.sort_values("date").drop_duplicates("date")
    df.to_csv(os.path.join(CLEAN, "tedpix.csv"), index=False)
    write_status("tedpix", True, f"{len(df)} روز ({df.date.min().date()}→{df.date.max().date()})")
    return df

def _parse_policy_html(html):
    s = BeautifulSoup(html, "lxml"); rows = []
    for t in s.find_all("table"):
        hdr = fa2en(t.get_text(" ", strip=True))[:300]
        if "بین" not in hdr or "قاعده" not in hdr: continue
        for tr in t.find_all("tr"):
            c = [fa2en(td.get_text(strip=True)) for td in tr.find_all(["td", "th"])]
            if len(c) >= 5 and re.match(r"\d{4}/\d{2}/\d{2}", c[0]):
                y, m, d = map(int, c[0].split("/"))
                rows.append({"jdate": c[0], "date": jdatetime.date(y, m, d).togregorian().isoformat(),
                             "interbank": to_float(c[1]), "repo_min": to_float(c[2]),
                             "corridor_ceiling": to_float(c[3]), "corridor_floor": to_float(c[4])})
    return rows

def run_policy_rates(wayback=True):
    os.makedirs(os.path.join(RAW, "cbi_policy"), exist_ok=True)
    rows = []
    url = "https://www.cbi.ir/PolicyRates/policyrates_fa.aspx"
    try:
        get("https://www.cbi.ir/"); h = get(url).content.decode("utf8", "ignore")
        open(os.path.join(RAW, "cbi_policy", "current.html"), "w", encoding="utf8").write(h)
        rows += _parse_policy_html(h)
    except Exception as e:
        log.warning("policy rates live failed: %s", e)
    if wayback:
        try:
            cdx = get("https://web.archive.org/cdx/search/cdx?url=cbi.ir/PolicyRates/policyrates_fa.aspx"
                      "&filter=statuscode:200&fl=timestamp&collapse=timestamp:6", timeout=90).text.split()
            for ts in cdx:
                p = os.path.join(RAW, "cbi_policy", f"wb_{ts}.html")
                if not os.path.exists(p):
                    try:
                        h = get(f"https://web.archive.org/web/{ts}id_/https://www.cbi.ir/PolicyRates/policyrates_fa.aspx", timeout=90).content.decode("utf8", "ignore")
                        open(p, "w", encoding="utf8").write(h)
                    except Exception as e:
                        log.warning("wb %s: %s", ts, e); continue
                rows += _parse_policy_html(open(p, encoding="utf8").read())
        except Exception as e:
            log.warning("wayback cdx failed: %s", e)
    df = pd.DataFrame(rows).drop_duplicates("date").sort_values("date")
    df.to_csv(os.path.join(CLEAN, "cbi_policy_rates.csv"), index=False)
    write_status("cbi_policy_rates", len(df) > 0, f"{len(df)} هفته ({df.date.min()}→{df.date.max()})" if len(df) else "ناموفق")
    return df

def run_us_cpi():
    rows = []
    try:
        for a, b in [(2000, 2009), (2010, 2019), (2020, dt.date.today().year)]:
            r = session().post("https://api.bls.gov/publicAPI/v2/timeseries/data/",
                               json={"seriesid": ["CUSR0000SA0"], "startyear": str(a), "endyear": str(b)}, timeout=60).json()
            for x in r["Results"]["series"][0]["data"]:
                if x["period"].startswith("M") and x["period"] != "M13" and to_float(x["value"]) is not None:
                    rows.append({"date": f"{x['year']}-{x['period'][1:]}-01", "us_cpi": to_float(x["value"])})
            time.sleep(1)
        src = "BLS CUSR0000SA0 (=FRED CPIAUCSL)"
    except Exception as e:
        log.warning("BLS failed (%s); trying FRED", e)
        txt = get("https://fred.stlouisfed.org/graph/fredgraph.csv?id=CPIAUCSL").text
        f = pd.read_csv(io.StringIO(txt)); f.columns = ["date", "us_cpi"]; rows = f.to_dict("records"); src = "FRED CPIAUCSL"
    df = pd.DataFrame(rows).drop_duplicates("date").sort_values("date")
    df.to_csv(os.path.join(CLEAN, "us_cpi.csv"), index=False)
    write_status("us_cpi", len(df) > 0, f"{src}: {len(df)} ماه ({df.date.min()}→{df.date.max()})")
    return df


# ---------------------------------------------------------------- نسخه ۲: تاریخچه کامل نرخ‌های سیاستی
# صفحه نرخ‌های سیاستی بانک مرکزی یک فهرست کشویی سال دارد (۱۳۹۹ تا امروز)؛ با postback هر سال کامل دریافت می‌شود.
# پیش از ۱۳۹۹/۱۱/۲۵ (آغاز جدول صفحه)، کف و سقف دالان از اطلاعیه‌های رسمی بانک مرکزی ثبت شده است:
POLICY_EVENTS_1399 = [  # (تاریخ اجرا، سقف دالان، کف دالان، منبع)
    ("1399/03/10", 22.0, 10.0, "آغاز اجرای دالان نرخ سود (اطلاعیه بانک مرکزی، خرداد ۱۳۹۹)"),
    ("1399/04/04", 22.0, 12.0, "افزایش کف دالان از ۱۰ به ۱۲ درصد (مصوبه هیئت عامل، ۴ تیر ۱۳۹۹)"),
    ("1399/04/14", 22.0, 13.0, "افزایش کف دالان به ۱۳ درصد (مصوبه ۱۲ تیر، اجرا از ۱۴ تیر ۱۳۹۹)"),
    ("1399/05/23", 22.0, 14.0, "افزایش کف دالان به ۱۴ درصد (گزارش «نگاهی به اقتصاد»، فصلنامه روند ۱۳۹۹)"),
]

def _parse_policy_year(html):
    s = BeautifulSoup(html, "lxml"); rows = []
    for t in s.find_all("table"):
        if "قاعده" not in t.get_text(): continue
        for tr in t.find_all("tr"):
            c = [fa2en(td.get_text(strip=True)) for td in tr.find_all("td")]
            if len(c) >= 5 and re.match(r"\d{4}/\d{2}/\d{2}", c[0]):
                y, m, d = map(int, c[0].split("/"))
                rows.append({"jdate": c[0], "date": jdatetime.date(y, m, d).togregorian().isoformat(),
                             "interbank": to_float(c[1]), "repo_min": to_float(c[2]),
                             "corridor_ceiling": to_float(c[3]), "corridor_floor": to_float(c[4]), "source": "cbi.ir نرخ‌های سیاستی"})
    return rows

def run_policy_rates_full():
    import requests
    od = os.path.join(RAW, "cbi_policy"); os.makedirs(od, exist_ok=True)
    u = "https://www.cbi.ir/PolicyRates/policyrates_fa.aspx"
    rows = []
    try:
        S = requests.Session(); S.headers.update(HEADERS)
        S.get("https://www.cbi.ir/", timeout=60)
        r = S.get(u, timeout=60)
        years = [o.get("value") for o in BeautifulSoup(r.text, "lxml").select("select option")]
        for y in years:
            s = BeautifulSoup(r.text, "lxml")
            data = {i.get("name"): i.get("value", "") for i in s.find_all("input") if i.get("type") == "hidden"}
            sel = s.find("select")
            data["__EVENTTARGET"] = sel.get("name"); data[sel.get("name")] = y
            r = S.post(u, data=data, timeout=90)
            open(os.path.join(od, f"year_{y}.html"), "w", encoding="utf8").write(r.text)
            time.sleep(1)
    except Exception as e:
        log.warning("policy rates postback failed (using saved files): %s", e)
    import glob as _g
    for p in sorted(_g.glob(os.path.join(od, "year_*.html"))):
        rows += _parse_policy_year(open(p, encoding="utf8").read())
    df = pd.DataFrame(rows).drop_duplicates("jdate").sort_values("date")
    # دوره پیش از جدول صفحه: گام‌های رسمی دالان (هفتگی)
    first = df.date.min() if len(df) else "2100-01-01"
    ev = []
    for k, (jd, ce, fl, src) in enumerate(POLICY_EVENTS_1399):
        y, m, d = map(int, jd.split("/")); a = pd.Timestamp(jdatetime.date(y, m, d).togregorian())
        if k + 1 < len(POLICY_EVENTS_1399):
            y2, m2, d2 = map(int, POLICY_EVENTS_1399[k + 1][0].split("/")); b = pd.Timestamp(jdatetime.date(y2, m2, d2).togregorian())
        else:
            b = pd.Timestamp(first)
        for t in pd.date_range(a, b - pd.Timedelta(days=1), freq="7D"):
            if t >= pd.Timestamp(first): break
            ev.append({"jdate": jdatetime.date.fromgregorian(date=t.date()).strftime("%Y/%m/%d"), "date": t.date().isoformat(),
                       "interbank": np.nan, "repo_min": np.nan, "corridor_ceiling": ce, "corridor_floor": fl, "source": src})
    df = pd.concat([pd.DataFrame(ev), df]).sort_values("date").reset_index(drop=True)
    df.to_csv(os.path.join(CLEAN, "cbi_policy_rates.csv"), index=False)
    write_status("cbi_policy_rates", len(df) > 0, f"{len(df)} هفته؛ دالان نرخ سود از {df.jdate.iloc[0]} ، نرخ بین‌بانکی از "
                 f"{df.dropna(subset=['interbank']).jdate.iloc[0]} تا {df.jdate.iloc[-1]}")
    return df

if __name__ == "__main__":
    import sys
    w = sys.argv[1:] or ["tgju", "tedpix", "policy", "uscpi"]
    if "tgju" in w: run_tgju()
    if "tedpix" in w: run_tedpix()
    if "uscpi" in w: run_us_cpi()
    if "policy" in w: run_policy_rates_full()
