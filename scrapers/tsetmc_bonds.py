"""اسکرپر اوراق دولتی فرابورس (اخزا = اسناد خزانه اسلامی، اراد = مرابحه عام دولت).

منابع:
  * TSETMC (cdn.tsetmc.com) — فهرست کامل نمادها (فعال و سررسیدشده)، مشخصات، و تاریخچه کامل قیمت روزانه.
    (سایت ifb.ir از سرور ما در دسترس نبود؛ داده‌های معاملاتی فرابورس در TSETMC منتشر می‌شود.)
  * Rahavard365 — YTM روز و دوره پرداخت سود اراد؛ از آن «نرخ کوپن ضمنی» هر اراد استخراج می‌شود
    (چون نرخ سود اسمی اراد در TSETMC منتشر نمی‌شود).

خروجی:
  data/raw/tsetmc/instruments.json, data/raw/tsetmc/hist/<insCode>.json
  data/clean/bonds_instruments.csv, data/clean/bonds_daily.csv
"""
import os, re, json, time, datetime as dt
import pandas as pd
import jdatetime
from .common import get, RAW, CLEAN, log, write_status, save_json

TSE = "https://cdn.tsetmc.com/api"
H = {"Referer": "https://www.tsetmc.com/"}
OUT = os.path.join(RAW, "tsetmc"); os.makedirs(os.path.join(OUT, "hist"), exist_ok=True)

def search_all(prefixes=("اخزا", "اراد")):
    found = {}
    def rec(q, depth=0):
        r = get(f"{TSE}/Instrument/GetInstrumentSearch/{q}", headers=H).json()["instrumentSearch"]
        for x in r: found[x["insCode"]] = x
        if len(r) >= 40 and depth < 4:
            for d in "0123456789": rec(q + d, depth + 1)
    for p in prefixes: rec(p)
    return [x for x in found.values() if x["lVal18AFC"].strip().startswith(prefixes)]

def parse_maturity(lval18, lval30):
    """تاریخ سررسید: اول از نماد لاتین (YYMMDD میلادی، مثل TreasuryBill261214)، سپس از نام فارسی (YYMMDD شمسی)."""
    m = re.search(r"(\d{6})\s*$", (lval18 or "").strip())
    if m:
        s = m.group(1)
        try: return dt.date(2000 + int(s[:2]), int(s[2:4]), int(s[4:6]))
        except ValueError: pass
    m = re.search(r"(\d{6})\s*$", (lval30 or "").strip())
    if m:
        s = m.group(1); yy = int(s[:2]); y = 1300 + yy if yy >= 50 else 1400 + yy
        try: return jdatetime.date(y, int(s[2:4]), int(s[4:6])).togregorian()
        except ValueError: pass
    return None

def instrument_info(ic):
    return get(f"{TSE}/Instrument/GetInstrumentInfo/{ic}", headers=H).json()["instrumentInfo"]

def history(ic):
    return get(f"{TSE}/ClosingPrice/GetClosingPriceDailyList/{ic}/0", headers=H, timeout=60).json()["closingPriceDaily"]

def rahavard_implied(symbols):
    """YTM روز از ره‌آورد برای نمادهای فعال؛ خروجی: dict symbol -> {ytm, price, date, interval}."""
    out = {}
    try:
        lst = get("https://rahavard365.com/api/v2/market-data/bonds").json()["data"]
        intervals = {x["name"]: x.get("payment_interval_months") for x in lst}
    except Exception as e:
        log.warning("rahavard list failed: %s", e); intervals = {}
    for s in symbols:
        try:
            d = get(f"https://rahavard365.com/api/v2/search?keyword={s}").json()["data"]
            d = [x for x in d if x["trade_symbol"] == s]
            if not d: continue
            a = get(f"https://rahavard365.com/api/v2/asset/{d[0]['entity_id']}").json()["data"]
            y = (a.get("Ytm") or {}).get("ytm")
            lt = a.get("last_trade") or {}
            if y:
                out[s] = {"ytm": y, "price": lt.get("close_price"), "time": lt.get("end_date_time"),
                          "interval": intervals.get(s, 6)}
        except Exception as e:
            log.warning("rahavard %s: %s", s, e)
        time.sleep(0.4)
    return out

def run(full=True):
    items = search_all()
    log.info("found %d bond instruments", len(items))
    rows = []
    for i, x in enumerate(items):
        ic = x["insCode"]
        try:
            info = instrument_info(ic)
        except Exception as e:
            log.warning("info %s: %s", ic, e); info = {}
        mat = parse_maturity(info.get("lVal18") or "", x.get("lVal30"))
        rows.append({"insCode": ic, "symbol": x["lVal18AFC"].strip(), "name": x["lVal30"].strip(),
                     "type": "akhza" if x["lVal18AFC"].startswith("اخزا") else "arad",
                     "latin": info.get("lVal18"), "isin": info.get("cIsin"),
                     "issued_qty": info.get("zTitad"), "face_value": 1_000_000,
                     "maturity": mat.isoformat() if mat else None,
                     "maturity_jalali": jdatetime.date.fromgregorian(date=mat).strftime("%Y/%m/%d") if mat else None,
                     "active": int(x.get("lastDate") == 1)})
        hp = os.path.join(OUT, "hist", f"{ic}.json")
        if full or not os.path.exists(hp) or x.get("lastDate") == 1:
            try:
                save_json(history(ic), hp)
            except Exception as e:
                log.warning("hist %s: %s", ic, e)
        if i % 25 == 0: log.info("bonds %d/%d", i, len(items))
        time.sleep(0.15)
    inst = pd.DataFrame(rows)
    save_json(items, os.path.join(OUT, "instruments.json"))
    # کوپن ضمنی اراد
    act = inst[(inst.type == "arad") & (inst.active == 1)].symbol.tolist()
    rh = rahavard_implied(act)
    rp = os.path.join(OUT, "rahavard_ytm.json")
    if os.path.exists(rp):  # حفظ کوپن‌های ضمنی قبلی (نمادهایی که دیگر فعال نیستند یا ره‌آورد در دسترس نبود)
        old = json.load(open(rp, encoding="utf8"))
        rh = {**old, **rh}
    save_json(rh, rp)
    inst.to_csv(os.path.join(CLEAN, "bonds_instruments.csv"), index=False)
    # تاریخچه روزانه
    recs = []
    for _, r in inst.iterrows():
        hp = os.path.join(OUT, "hist", f"{r.insCode}.json")
        if not os.path.exists(hp): continue
        for d in json.load(open(hp, encoding="utf8")):
            if d.get("qTotTran5J", 0) <= 0: continue
            s = str(d["dEven"]); date = dt.date(int(s[:4]), int(s[4:6]), int(s[6:]))
            recs.append({"date": date.isoformat(), "insCode": r.insCode, "symbol": r.symbol, "type": r.type,
                         "close": d["pClosing"], "last": d["pDrCotVal"], "volume": d["qTotTran5J"],
                         "value": d["qTotCap"], "trades": d["zTotTran"], "maturity": r.maturity})
    daily = pd.DataFrame(recs).sort_values(["date", "symbol"])
    daily.to_csv(os.path.join(CLEAN, "bonds_daily.csv"), index=False)
    write_status("tsetmc_bonds", len(daily) > 0,
                 f"{len(inst)} نماد (اخزا {sum(inst.type=='akhza')}، اراد {sum(inst.type=='arad')})، "
                 f"{len(daily)} رکورد روزانه از {daily.date.min()} تا {daily.date.max()}؛ ره‌آورد YTM برای {len(rh)} اراد")
    return inst, daily

if __name__ == "__main__":
    run()
