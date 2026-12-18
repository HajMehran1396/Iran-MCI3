"""تبدیل فایل‌های خام بانک مرکزی به سری‌های تمیز:
  data/clean/cbi_monetary_monthly.csv : نقدینگی (M2)، پایه پولی، بدهی بخش غیردولتی (هزار میلیارد ریال)
  data/clean/cbi_cpi_monthly.csv      : شاخص CPI، تورم ماهانه، نقطه‌به‌نقطه، دوازده‌ماهه (بانک مرکزی)
  data/clean/gdp_nonoil_quarterly.csv : تولید ناخالص داخلی بدون نفت به قیمت ثابت (فصلی)
"""
import os, re, glob, subprocess, unicodedata
import numpy as np, pandas as pd, jdatetime
from .common import RAW, CLEAN, log, write_status

DIG = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
def norm(t):
    t = unicodedata.normalize("NFKC", str(t)).translate(DIG)
    t = re.sub(r"[\u200e\u200f\u202a-\u202e\u200c]", " ", t)
    return t.replace("ي", "ی").replace("ك", "ک").replace("ـ", "")

NUM = re.compile(r"-?\d+(?:[/.,]\d+)?")
def nums(s):
    out = []
    for m in NUM.findall(s):
        m = m.replace("/", ".")
        if re.fullmatch(r"-?\d+,\d", m): m = m.replace(",", ".")
        m = m.replace(",", "")
        try: out.append(float(m))
        except ValueError: pass
    return out

def pick_current(vals):
    """از میان اعداد یک سطر، مانده ماه جاری و مانده ماه مشابه سال قبل را با تطبیق درصدهای رشد پیدا می‌کند."""
    bal = [v for v in vals if abs(v) >= 100]
    pct = [v for v in vals if abs(v) < 100]
    matches = []
    for a in bal:
        for b in bal:
            if a is b or b <= 0: continue
            g = (a / b - 1) * 100
            if any(abs(g - p) <= 0.15 for p in pct): matches.append((a, b))
    if not matches: return None, None
    from collections import Counter
    cur = Counter(a for a, b in matches).most_common(1)[0][0]
    partners = [b for a, b in matches if a == cur]
    return cur, min(partners)

LABELS = {"m2": "نقدینگی", "base": "پایه پولی", "credit": "بدهی بخش غیردولتی"}

def rows_from_file(p):
    if p.endswith(".pdf"):
        t = subprocess.run(["pdftotext", "-layout", p, "-"], capture_output=True).stdout.decode("utf8", "ignore")
        for line in norm(t).splitlines():
            vals = nums(line)
            label = re.sub(r"[\d\-/.,()%\s]+", " ", line).strip()
            yield label, vals
    else:
        x = pd.read_excel(p, sheet_name=None, header=None)
        for sh, df in x.items():
            for _, r in df.iterrows():
                cells = [c for c in r.tolist() if not (isinstance(c, float) and np.isnan(c))]
                txt = [norm(c).strip() for c in cells if isinstance(c, str)]
                vals = [float(c) for c in cells if isinstance(c, (int, float)) and not isinstance(c, bool)]
                for lab in txt:
                    yield lab, vals

def clean_label(l):
    l = re.sub(r"\(.*?\)|\d", "", l); return re.sub(r"\s+", " ", l).strip(" :)(")

def parse_monetary():
    recs = []
    for p in sorted(glob.glob(os.path.join(RAW, "cbi_monetary", "*.*"))):
        b = os.path.basename(p); y, m = int(b[:4]), int(b[5:7])
        got = {}
        try:
            for lab, vals in rows_from_file(p):
                L = clean_label(lab)
                for k, target in LABELS.items():
                    if k in got: continue
                    if L == target or L.replace(" ", "") == target.replace(" ", ""):
                        cur, prev = pick_current(vals)
                        if cur: got[k] = (cur, prev)
        except Exception as e:
            log.warning("parse %s: %s", b, e)
        if "m2" in got:
            scale = 1000.0 if got["m2"][0] > 1e6 else 1.0   # میلیارد ریال → هزار میلیارد ریال
            rec = {"jyear": y, "jmonth": m, "file": b}
            for k, (c, pv) in got.items():
                rec[k] = c / scale; rec[k + "_yoy_file"] = (c / pv - 1) * 100 if pv else np.nan
            recs.append(rec)
        else:
            log.warning("no M2 found in %s", b)
    df = pd.DataFrame(recs).sort_values(["jyear", "jmonth"])
    df["date"] = [jdatetime.date(int(a), int(b), 1).togregorian().isoformat() for a, b in zip(df.jyear, df.jmonth)]
    # کنترل کیفیت: پرش‌های غیرعادی (خطای واحد)
    df.to_csv(os.path.join(CLEAN, "cbi_monetary_monthly.csv"), index=False)
    write_status("cbi_m2_base", len(df) > 0,
                 f"{len(df)} ماه نقدینگی ({df.jyear.min()}/{df.jmonth.iloc[0]:02d} → {df.jyear.max()}/{df.jmonth.iloc[-1]:02d})؛ "
                 f"پایه پولی {df['base'].notna().sum()} ماه، بدهی بخش غیردولتی {df['credit'].notna().sum()} ماه" if len(df) else "ناموفق")
    return df

MONTHS = ["فروردین", "اردیبهشت", "خرداد", "تیر", "مرداد", "شهریور", "مهر", "آبان", "آذر", "دی", "بهمن", "اسفند"]
def parse_cpi():
    recs, chart = [], []
    for p in sorted(glob.glob(os.path.join(RAW, "cbi_cpi", "*.pdf"))):
        b = os.path.basename(p); y, m = int(b[:4]), int(b[5:7])
        raw = subprocess.run(["pdftotext", p, "-"], capture_output=True).stdout.decode("utf8", "ignore")
        t = re.sub(r"\s+", " ", norm(raw))
        rec = {"jyear": y, "jmonth": m}
        mm = re.search(r"به عدد\s*([\d.,/]+)\s*رسید", t)
        if mm: rec["cpi_index_report"] = nums(mm.group(1))[0]
        mm = re.search(r"رسید.{0,40}?ماه قبل معادل\s*([\d/.]+)\s*درصد\s*(افزایش|کاهش)", t)
        if mm: rec["mom"] = nums(mm.group(1))[0] * (1 if mm.group(2) == "افزایش" else -1)
        mm = re.search(r"مشابه سال قبل معادل\s*([\d/.]+)\s*درصد", t)
        if mm: rec["p2p"] = nums(mm.group(1))[0]
        mm = re.search(r"دوازده ماه منتهی.{0,120}?معادل\s*([\d/.]+)\s*درصد", t)
        if mm: rec["infl_12m"] = nums(mm.group(1))[0]
        mm = re.search(r"\((1[34]\d\d)\s*=\s*100", t) or re.search(r"100\s*=\s*(1[34]\d\d)", t)
        if mm: rec["base_year"] = int(mm.group(1))
        if not (rec.get("cpi_index_report", 0) > 50 and rec.get("p2p") is not None and rec.get("mom") is not None
                and -5 < rec["mom"] < 25 and -5 < rec["p2p"] < 150):
            rec = {"jyear": y, "jmonth": m}
        recs.append(rec)
        # نمودارهای ۱۳ماهه (نسخه layout)
        lay = norm(subprocess.run(["pdftotext", "-layout", p, "-"], capture_output=True).stdout.decode("utf8", "ignore"))
        L13 = [nums(l) for l in lay.splitlines() if len(nums(l)) == 13]
        L13 = [v for v in L13 if all(-30 < x < 300 for x in v) and not any(x > 1300 for x in v)]
        ok = False
        if len(L13) >= 3 and max(abs(x) for x in L13[1]) < 25:
            implied = (np.prod([1 + x / 100 for x in L13[1][1:13]]) - 1) * 100
            ok = abs(implied - L13[2][12]) < 2.5
        if not ok and len(L13) >= 3:
            log.info("cpi chart rejected (inconsistent) %s", b)
        if ok:
            for key, v in zip(["infl_12m", "mom", "p2p"], L13[:3]):
                for k in range(13):
                    back = 12 - k; yy, mo = y, m - back
                    while mo <= 0: mo += 12; yy -= 1
                    chart.append({"jyear": yy, "jmonth": mo, key: v[k], "src": b})
    df = pd.DataFrame(recs)
    ch = pd.DataFrame(chart)
    if len(ch):
        ch = ch.sort_values("src").groupby(["jyear", "jmonth"]).last().reset_index()
        df = df.merge(ch.drop(columns=["src"]).rename(columns={"infl_12m": "infl_12m_chart", "mom": "mom_chart", "p2p": "p2p_chart"}),
                      on=["jyear", "jmonth"], how="outer")
        for k in ["infl_12m", "mom", "p2p"]:
            if k not in df: df[k] = np.nan
            df[k] = df[k].fillna(df[k + "_chart"])
    df = df.sort_values(["jyear", "jmonth"]).reset_index(drop=True)
    df["date"] = [jdatetime.date(int(a), int(b), 15).togregorian().isoformat() for a, b in zip(df.jyear, df.jmonth)]
    df.to_csv(os.path.join(CLEAN, "cbi_cpi_monthly.csv"), index=False)
    write_status("cbi_cpi", len(df) > 0, f"{df['p2p'].notna().sum()} ماه تورم نقطه‌به‌نقطه، {df['mom'].notna().sum()} ماه تورم ماهانه، "
                 f"{df['infl_12m'].notna().sum()} ماه تورم ۱۲ماهه ({df.jyear.min()}–{df.jyear.max()})")
    return df

def parse_gdp():
    out = []
    for fn, base in [("qna_12297.xlsx", 1400), ("qna_16443.xlsx", 1395)]:
        p = os.path.join(RAW, "cbi_na", fn)
        if not os.path.exists(p): continue
        x = pd.read_excel(p, sheet_name=None, header=None)
        sh = None
        for k, d0 in x.items():
            nk = norm(k); title = " ".join(norm(c) for c in d0.iloc[:3].values.ravel() if isinstance(c, str))
            if ("ثابت" in nk or "ثابت" in title) and ("تولید" in nk or "تولید" in title) and "رشد" not in nk + title \
               and "تعدیل" not in nk and "بعد از" not in title and "سهم" not in nk + title and "سالانه" not in title:
                sh = k; break
        if sh is None: continue
        df = x[sh]
        hdr_row = next(i for i in range(10) if any(isinstance(c, str) and c.strip() == "سال" for c in df.iloc[i]))
        hdr = [norm(c) if isinstance(c, str) else "" for c in df.iloc[hdr_row]]
        ci = next((i for i, h in enumerate(hdr) if "بدون نفت" in h or "غیرنفتی" in h.replace(" ", "")), None)
        cg = next((i for i, h in enumerate(hdr) if "تولید ناخالص داخلی" in h and "بدون" not in h and "سال" not in h), None)
        co = next((i for i, h in enumerate(hdr) if "نفت" in h and "بدون" not in h), None)
        log.info("gdp %s sheet=%s nonoil=%s total=%s oil=%s", fn, sh, ci, cg, co)
        if ci is None and (cg is None or co is None): continue
        yr = None
        for i in range(hdr_row + 1, len(df)):
            r = df.iloc[i]
            if pd.notna(r[1]) and str(r[1]).strip().isdigit(): yr = int(r[1])
            q = r[2]
            if yr and pd.notna(q) and str(q).strip() in "1234" and str(q).strip():
                nonoil = float(r[ci]) if ci is not None else float(r[cg]) - float(r[co])
                out.append({"jyear": yr, "q": int(q), "gdp_nonoil": nonoil,
                            "gdp_total": float(r[cg]) if cg is not None else np.nan, "base": base})
            if pd.isna(q) and yr and i > hdr_row + 8 and pd.isna(r[2]): pass
    df = pd.DataFrame(out)
    if not len(df):
        write_status("gdp_nonoil", False, "ناموفق"); return df
    # رشد سالانه هر پایه، سپس پیوند: پایه ۱۴۰۰ اولویت دارد
    res = []
    for base, g in df.groupby("base"):
        g = g.drop_duplicates(["jyear", "q"]).sort_values(["jyear", "q"]).copy()
        g["growth_yoy"] = g["gdp_nonoil"].pct_change(4) * 100
        res.append(g)
    df = pd.concat(res)
    df = df.sort_values("base", ascending=False)
    gfill = df.dropna(subset=["growth_yoy"]).drop_duplicates(["jyear", "q"]).set_index(["jyear", "q"])["growth_yoy"]
    df = df.drop_duplicates(["jyear", "q"]).sort_values(["jyear", "q"])
    df["growth_yoy"] = [gfill.get((a, b), np.nan) for a, b in zip(df.jyear, df.q)]
    df["date"] = [jdatetime.date(int(a), int(3 * (b - 1) + 2), 15).togregorian().isoformat() for a, b in zip(df.jyear, df.q)]
    df.to_csv(os.path.join(CLEAN, "gdp_nonoil_quarterly.csv"), index=False)
    write_status("gdp_nonoil", True, f"{len(df)} فصل تولید بدون نفت به قیمت ثابت ({df.jyear.min()}–{df.jyear.max()})")
    return df

if __name__ == "__main__":
    print(parse_gdp().tail()); print(parse_cpi().tail(15)); print(parse_monetary().tail())
