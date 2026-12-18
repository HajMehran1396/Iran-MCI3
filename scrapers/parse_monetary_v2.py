"""استخراج دوبارهٔ نقدینگی (M2)، پایه پولی و بدهی بخش غیردولتی از فایل‌های «گزیدهٔ آمارهای پولی و بانکی» بانک مرکزی.

اصلاح نسبت به نسخه ۱: در فایل‌های اسفند (ستون‌ها سالانه‌اند) نسخه قبلی ماندهٔ «اسفند سال قبل» را برمی‌داشت
(مثلاً نقدینگی ۱۳۹۹/۱۲ = ماندهٔ اسفند ۱۳۹۸ و رشد صفر). اکنون ستون ماه جاری از روی جهت جدول
(Excel: آخرین ستون مانده؛ PDF: نخستین ستون مانده از چپ) تعیین و با درصدهای رشد منتشرشده در همان فایل
تطبیق داده می‌شود؛ سپس کل سری با رشد سالانه منتشرشده کنترل می‌شود.
خروجی: data/clean/cbi_monetary_monthly.csv ، data/clean/cbi_monetary_validation.csv
"""
import os, re, glob, subprocess
import numpy as np, pandas as pd, jdatetime
from .common import RAW, CLEAN, log, write_status
from .parse_cbi import norm, nums

TARGETS = {"m2": ["نقدینگی"], "base": ["پایه پولی"], "credit": ["بدهی بخش غیردولتی"]}

def clean_label(l):
    l = re.sub(r"\(.*?\)|[\d\-/.,()%:]", " ", l)
    return re.sub(r"\s+", " ", l).strip()

def choose(vals, newest_last):
    bal = [v for v in vals if abs(v) >= 100]
    if len(bal) >= 3:  # حذف ستون‌های غیرمانده (مثلاً تغییر مطلق) که بسیار کوچک‌تر از مانده‌ها هستند
        med = float(np.median(bal)); bal = [v for v in bal if v >= 0.3 * med]
    pct = [v for v in vals if abs(v) < 100]
    if len(bal) < 2: return None
    cur = bal[-1] if newest_last else bal[0]
    best = None
    for b in bal:
        if b is cur or b <= 0: continue
        g = (cur / b - 1) * 100
        if g >= 100 or g <= -50: continue
        if any(abs(g - p) <= 0.15 for p in pct):
            if best is None or g > best[1]: best = (b, g)
    return cur, (best[0] if best else np.nan), (best[1] if best else np.nan), len(bal)

def rows_pdf(p):
    t = subprocess.run(["pdftotext", "-layout", p, "-"], capture_output=True).stdout.decode("utf8", "ignore")
    t = t.replace("\u066b", "/").replace("\u066c", "")
    for line in norm(t).splitlines():
        lab = clean_label(re.sub(r"-?\d[\d/.,]*", " ", line))
        yield "pdf", lab, nums(line)

def rows_xls(p):
    x = pd.read_excel(p, sheet_name=None, header=None)
    order = sorted(x.items(), key=lambda kv: (0 if "سيستم" in kv[0] or "سیستم" in kv[0] else 1 if "عمده" in kv[0] else 2))
    for sh, df in order:
        for _, r in df.iterrows():
            cells = r.tolist()
            labs = [clean_label(norm(c)) for c in cells if isinstance(c, str)]
            vals = [float(c) for c in cells if isinstance(c, (int, float)) and not isinstance(c, bool) and not (isinstance(c, float) and np.isnan(c))]
            for lab in labs:
                yield "xls", lab, vals

def parse_file(p):
    got = {}
    gen = rows_pdf(p) if p.endswith(".pdf") else rows_xls(p)
    for kind, lab, vals in gen:
        for k, names in TARGETS.items():
            if k in got: continue
            if any(lab.replace(" ", "") == n.replace(" ", "") for n in names):
                ch = choose(vals, newest_last=(kind == "xls"))
                if ch: got[k] = ch
    return got

def run():
    recs = []
    for p in sorted(glob.glob(os.path.join(RAW, "cbi_monetary", "1[34]*_[0-9][0-9].*"))):
        b = os.path.basename(p); y, m = int(b[:4]), int(b[5:7])
        try:
            got = parse_file(p)
        except Exception as e:
            log.warning("monetary %s: %s", b, e); got = {}
        rec = {"jyear": y, "jmonth": m, "file": b}
        for k, (cur, prev, g, nb) in got.items():
            scale = 1000.0 if cur > 2e5 else 1.0   # میلیارد ریال → هزار میلیارد ریال
            rec[k] = cur / scale; rec[k + "_prev_year"] = prev / scale if prev == prev else np.nan; rec[k + "_yoy_file"] = g
        recs.append(rec)
        if "m2" not in got: log.warning("no M2 in %s", b)
    df = pd.DataFrame(recs).sort_values(["jyear", "jmonth"]).drop_duplicates(["jyear", "jmonth"], keep="last").reset_index(drop=True)
    # ---- اعتبارسنجی
    full = pd.DataFrame([(y, m) for y in range(df.jyear.min(), df.jyear.max() + 1) for m in range(1, 13)], columns=["jyear", "jmonth"])
    df = full.merge(df, on=["jyear", "jmonth"], how="left")
    last = df.dropna(subset=["m2"]).index.max(); df = df.loc[:last]
    v = pd.DataFrame({"jyear": df.jyear, "jmonth": df.jmonth, "file": df.file, "m2": df.m2})
    v["yoy_series"] = (df.m2 / df.m2.shift(12) - 1) * 100
    v["yoy_file"] = df.m2_yoy_file
    v["diff_yoy"] = v.yoy_series - v.yoy_file
    v["prev_year_in_file"] = df.m2_prev_year
    v["prev_year_in_series"] = df.m2.shift(12)
    v["diff_prev_level_pct"] = (v.prev_year_in_series / v.prev_year_in_file - 1) * 100
    v["mom"] = (df.m2 / df.m2.shift(1) - 1) * 100
    v["flag_zero_growth"] = v.mom.abs() < 1e-9
    v["flag_dup_lastyear"] = (df.m2 - df.m2.shift(12)).abs() < 1e-9
    v["flag_mom_outlier"] = (v.mom < -5) | (v.mom > 15)
    v["flag_yoy_mismatch"] = v.diff_yoy.abs() > 0.3
    v["missing"] = df.m2.isna()
    v.to_csv(os.path.join(CLEAN, "cbi_monetary_validation.csv"), index=False)
    df["date"] = [jdatetime.date(int(a), int(b), 1).togregorian().isoformat() for a, b in zip(df.jyear, df.jmonth)]
    df.to_csv(os.path.join(CLEAN, "cbi_monetary_monthly.csv"), index=False)
    nflag = int((v.flag_zero_growth | v.flag_dup_lastyear | v.flag_mom_outlier | v.flag_yoy_mismatch).sum())
    write_status("cbi_m2_base", True, f"{df.m2.notna().sum()} ماه نقدینگی ({df.jyear.iloc[0]}/{df.jmonth.iloc[0]:02d}→{df.jyear.iloc[-1]}/{df.jmonth.iloc[-1]:02d})؛ "
                 f"ماه ناموجود {int(v.missing.sum())}؛ ماه دارای هشدار کنترل کیفیت {nflag}")
    return df, v

if __name__ == "__main__":
    d, v = run()
    print(v[v.flag_zero_growth | v.flag_dup_lastyear | v.flag_mom_outlier | v.flag_yoy_mismatch | v.missing].to_string())
