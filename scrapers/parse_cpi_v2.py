"""پردازش کامل گزارش‌های ماهانه شاخص بهای کالاها و خدمات مصرفی بانک مرکزی (همه سال‌های پایه).

برای هر گزارش (data/raw/cbi_cpi/YYYY_MM.pdf):
  * سال پایه گزارش، و از «جدول شماره ۱»: عدد شاخص کل ماه، تورم ماهانه و نقطه‌به‌نقطه منتشرشده
  * تورم دوازده‌ماهه منتشرشده (متن خلاصه نتایج)
  * «جدول شماره ۳» (اعداد شاخص کل به تفکیک ماه در سال‌های مختلف) — سری کامل شاخص به پایه همان گزارش
  * در گزارش‌های پایه ۱۴۰۰ (قالب جدید): جدول ماهانه از فروردین ۱۴۰۰ (شاخص، ماهانه، نقطه‌به‌نقطه، ۱۲ماهه)
خروجی‌ها:
  data/clean/cbi_cpi_reports.csv     : یک سطر برای هر گزارش (ارقام منتشرشده همان ماه)
  data/clean/cbi_cpi_by_base.csv     : شاخص هر ماه به تفکیک سال پایه (آخرین ویرایش منتشرشده)
  data/clean/cbi_cpi_monthly.csv     : سری یکپارچه پایه ۱۴۰۰ (پیوند زنجیره‌ای) + نرخ‌های بازمحاسبه و منتشرشده
  data/clean/cbi_cpi_links.csv       : ماه‌های پیوند و ضرایب
  data/clean/cbi_cpi_comparison.csv  : مقایسه نرخ‌های بازمحاسبه‌شده با ارقام منتشرشده
"""
import os, re, glob, subprocess
from collections import Counter
import numpy as np, pandas as pd, jdatetime
from .common import RAW, CLEAN, log, write_status
from .pdfrows import pages_words, rows, merge_tokens, to_num, norm

AR = re.compile(r"[\u0600-\u06FF]")
def logical(ws):
    return [w[4][::-1] if AR.search(w[4]) else w[4] for w in ws]

def ptext(ws):
    return " ".join(logical(ws))

def months_between(a, b):
    return (b[0] - a[0]) * 12 + (b[1] - a[1])

def add_months(y, m, k):
    t = y * 12 + (m - 1) + k
    return t // 12, t % 12 + 1

BASE_RE = [re.compile(r"\(?(1[34]\d\d)=100\)?"), re.compile(r"100=(1[34]\d\d)")]

def find_base(pages):
    c = Counter()
    for ws in pages:
        for w in ws:
            t = w[4].replace(" ", "")
            for r in BASE_RE:
                for m in r.findall(t): c[int(m)] += 1
    return c.most_common(1)[0][0] if c else None

def numeric_row(r):
    toks = merge_tokens(r)
    vals = [(w, to_num(w[4])) for w in toks]
    return [(w, v) for w, v in vals if v is not None]

def parse_table1(pages):
    """سطر «شاخص کل» جدول ۱: [نقطه‌ای سال قبل، ماهانه سال قبل، نقطه‌ای، ماهانه، عدد شاخص، ضریب اهمیت ۱۰۰]."""
    for ws in pages:
        for y, r in rows(ws):
            lt = logical(r)
            if "شاخص" not in lt or "کل" not in lt: continue
            nv = [v for w, v in numeric_row(r)]
            if len(nv) >= 6 and abs(nv[5] - 100) < 0.01 and nv[4] > 1:
                return {"p2p_prev": nv[0], "mom_prev": nv[1], "p2p": nv[2], "mom": nv[3], "index": nv[4]}
    return {}

MONTHS = ["فروردین", "اردیبهشت", "خرداد", "تیر", "مرداد", "شهریور", "مهر", "آبان", "آذر", "دی", "بهمن", "اسفند"]
def parse_headline_12m(pdf, ry, rm):
    t = subprocess.run(["pdftotext", pdf, "-"], capture_output=True).stdout.decode("utf8", "ignore")
    t = re.sub(r"\s+", " ", norm(t)).replace("®", " ")
    t = re.sub(r"\s+", " ", t)
    mon = MONTHS[rm - 1]
    N = r"(\d+ ?/ ?\d+)"
    pats = [rf"دوازده ?ماه ?منتهی ?به ?{mon} ?ماه ?{ry} ?نسبت ?به ?{N}",
            rf"{N} ?دوازده ?ماه ?منتهی ?به ?{mon} ?ماه ?{ry-1}",
            rf"دوازده ?ماه ?منتهی ?به ?{mon} ?ماه ?{ry} ?نسبت ?به ?دوازده ?ماه ?منتهی ?به ?{mon} ?ماه ?{ry-1}[^\d]{{0,40}}?{N}"]
    for pt in pats:
        m = re.search(pt, t)
        if m:
            try: return float(m.group(1).replace(" ", "").replace("/", "."))
            except ValueError: pass
    return None

def parse_table3(pages):
    """جدول «اعداد شاخص کل به تفکیک ماه»: سطرهایی که راست‌ترین توکن آن سال است."""
    out = []
    start = None
    for i, ws in enumerate(pages):
        if "تفکیک" in ptext(ws) and "شاخص" in ptext(ws):
            # صفحه‌ای که سطر سال دارد
            yr_rows = [r for y, r in rows(ws) if r and re.fullmatch(r"1[34]\d\d", r[-1][4])]
            if len(yr_rows) >= 3: start = i; break
    if start is None: return out
    centers = None
    for ws in pages[start:start + 2]:
        cand = []
        for y, r in rows(ws):
            r = merge_tokens(r)
            # شماره صفحه («-۷-») گاهی با سطر اول صفحه بعد هم‌تراز می‌شود؛ حذف توکن‌های عدد صحیح کوتاه/خط تیره
            r = [w for w in r if not re.fullmatch(r"-?\d{1,2}-?|-", w[4])]
            if not r or not re.fullmatch(r"1[34]\d\d", r[-1][4]): continue
            yr = int(r[-1][4])
            if not (1360 <= yr <= 1410): continue
            nums = [(w, to_num(w[4])) for w in r[:-1]]
            if any(v is None for w, v in nums) or not nums: continue
            cand.append((yr, nums))
        full = [c for c in cand if len(c[1]) == 14]
        if full:
            centers = np.median(np.array([[(w[0] + w[2]) / 2 for w, v in c[1]] for c in full]), axis=0)
        if centers is None: continue
        for yr, nums in cand:
            for w, v in nums:
                k = int(np.argmin(np.abs(centers - (w[0] + w[2]) / 2)))
                if k == 0: out.append({"jyear": yr, "jmonth": 0, "annual_pct": v})
                elif k == 1: out.append({"jyear": yr, "jmonth": -1, "avg": v})
                else: out.append({"jyear": yr, "jmonth": 14 - k, "index": v})
    return out

def parse_newtable(pages, ry, rm):
    """قالب جدید (پایه ۱۴۰۰): سطرهای [۱۲ماهه، از ابتدای سال، نقطه‌ای، ماهانه، شاخص]."""
    seq = []
    for ws in pages:
        if "1400=100" not in "".join(w[4] for w in ws).replace(" ", ""): continue
        good = []
        for y, r in rows(ws):
            toks = [w for w in merge_tokens(r) if w[4] == "*" or to_num(w[4]) is not None]
            if toks and re.fullmatch(r"1[34]\d\d", toks[-1][4]): toks = toks[:-1]
            if len(toks) != 5: continue
            v = [None if w[4] == "*" else to_num(w[4]) for w in toks]
            if v[4] is None or v[4] < 50 or (v[3] is not None and not -15 < v[3] < 40): continue
            good.append(v)
        if len(good) >= 8: seq += good
    out = []
    n = len(seq)
    for k, v in enumerate(seq):
        y, m = add_months(ry, rm, -(n - 1 - k))
        out.append({"jyear": y, "jmonth": m, "infl_12m": v[0], "ytd": v[1], "p2p": v[2], "mom": v[3], "index": v[4]})
    return out

def parse_all():
    files = sorted(glob.glob(os.path.join(RAW, "cbi_cpi", "1[34]*_[0-9][0-9].pdf")))
    reps, t3, nt = [], [], []
    for p in files:
        b = os.path.basename(p); ry, rm = int(b[:4]), int(b[5:7])
        try:
            pages = pages_words(p)
        except Exception as e:
            log.warning("pdf %s: %s", b, e); continue
        base = find_base(pages)
        rec = {"jyear": ry, "jmonth": rm, "file": b, "base_year": base, "pages": len(pages)}
        rec.update({f"pub_{k}": v for k, v in parse_table1(pages).items()})
        rec["pub_infl_12m"] = parse_headline_12m(p, ry, rm)
        T3 = parse_table3(pages)
        for x in T3: t3.append({"rep_y": ry, "rep_m": rm, "base_year": base, **x})
        NT = parse_newtable(pages, ry, rm) if base == 1400 else []
        for x in NT: nt.append({"rep_y": ry, "rep_m": rm, "base_year": base, **x})
        if NT:
            last = NT[-1]
            rec.setdefault("pub_index", last["index"]); rec.setdefault("pub_mom", last["mom"]); rec.setdefault("pub_p2p", last["p2p"])
            if rec.get("pub_infl_12m") is None: rec["pub_infl_12m"] = last["infl_12m"]
        rec["t3_rows"] = len(T3); rec["newtable_rows"] = len(NT)
        reps.append(rec)
        log.info("%s base=%s idx=%s mom=%s p2p=%s 12m=%s t3=%d nt=%d", b, base, rec.get("pub_index"), rec.get("pub_mom"),
                 rec.get("pub_p2p"), rec.get("pub_infl_12m"), len(T3), len(NT))
    return pd.DataFrame(reps), pd.DataFrame(t3), pd.DataFrame(nt)

# ---------------------------------------------------------------- سری به تفکیک پایه و پیوند زنجیره‌ای
BASES = [1376, 1383, 1390, 1395, 1400]

def by_base_table(reps, t3, nt):
    recs = []
    if len(t3):
        x = t3[t3.jmonth.between(1, 12) & t3["index"].notna()].copy()
        x["src"] = "جدول ۳ گزارش " + x.rep_y.astype(str) + "/" + x.rep_m.map("{:02d}".format)
        x["vint"] = x.rep_y * 100 + x.rep_m; x["prio"] = 2
        recs.append(x[["base_year", "jyear", "jmonth", "index", "src", "vint", "prio"]])
    if len(nt):
        x = nt[nt["index"].notna()].copy()
        x["src"] = "جدول ماهانه گزارش " + x.rep_y.astype(str) + "/" + x.rep_m.map("{:02d}".format)
        x["vint"] = x.rep_y * 100 + x.rep_m; x["prio"] = 2
        recs.append(x[["base_year", "jyear", "jmonth", "index", "src", "vint", "prio"]])
    x = reps[reps.pub_index.notna()].copy()
    x["index"] = x.pub_index; x["src"] = "جدول ۱ گزارش " + x.jyear.astype(str) + "/" + x.jmonth.map("{:02d}".format)
    x["vint"] = x.jyear * 100 + x.jmonth; x["prio"] = 1
    recs.append(x[["base_year", "jyear", "jmonth", "index", "src", "vint", "prio"]])
    a = pd.concat(recs).dropna(subset=["base_year"])
    a["base_year"] = a.base_year.astype(int)
    # آخرین ویرایش منتشرشده (جدول‌های بلند بر جدول ۱ اولویت دارند)
    a = a.sort_values(["base_year", "jyear", "jmonth", "prio", "vint"])
    last = a.groupby(["base_year", "jyear", "jmonth"]).tail(1)
    nvint = a.groupby(["base_year", "jyear", "jmonth"])["index"].agg(["count", "min", "max"]).reset_index()
    last = last.merge(nvint, on=["base_year", "jyear", "jmonth"])
    return last.rename(columns={"count": "n_vintages", "min": "idx_min_vint", "max": "idx_max_vint"})

def chain_link(bb, ref=1400):
    """پیوند زنجیره‌ای به پایه ۱۴۰۰: از ماه پیوند به عقب، رشد ماهانه شاخص پایه قدیم اعمال می‌شود."""
    S = {b: g.set_index(["jyear", "jmonth"])["index"].sort_index() for b, g in bb.groupby("base_year")}
    bases = [b for b in BASES if b in S]
    ref = max(bases)
    cur = S[ref].copy()
    link_start = {ref: (ref, 1) if (ref, 1) in cur.index else cur.index.min()}
    out = {k: (v, ref) for k, v in cur.items() if k >= link_start[ref]}
    links = []
    newer = ref
    for old in sorted([b for b in bases if b < ref], reverse=True):
        so = S[old]
        lm = link_start[newer]
        common = [k for k in so.index if k in out and k >= lm]
        if not common:
            log.warning("no overlap %s-%s", old, newer); continue
        lm = min(common)
        f = out[lm][0] / so[lm]
        links.append({"old_base": old, "new_base": newer, "link_jyear": lm[0], "link_jmonth": lm[1],
                      "index_old_base": so[lm], "index_new_series": out[lm][0], "factor": f})
        start_old = (old, 1) if (old, 1) in so.index else so.index.min()
        for k, v in so.items():
            if k < lm and (k >= start_old or old == min(bases)):
                out[k] = (v * f, old)
        link_start[old] = start_old
        newer = old
    s = pd.DataFrame([{"jyear": k[0], "jmonth": k[1], "cpi_index": v, "src_base": b} for k, (v, b) in out.items()])
    return s.sort_values(["jyear", "jmonth"]).reset_index(drop=True), pd.DataFrame(links)

def build_monthly():
    reps, t3, nt = parse_all()
    reps.to_csv(os.path.join(CLEAN, "cbi_cpi_reports.csv"), index=False)
    t3.to_csv(os.path.join(CLEAN, "cbi_cpi_table3_raw.csv"), index=False)
    nt.to_csv(os.path.join(CLEAN, "cbi_cpi_newtable_raw.csv"), index=False)
    bb = by_base_table(reps, t3, nt)
    bb.to_csv(os.path.join(CLEAN, "cbi_cpi_by_base.csv"), index=False)
    s, links = chain_link(bb)
    links.to_csv(os.path.join(CLEAN, "cbi_cpi_links.csv"), index=False)
    # شبکه کامل ماه‌ها
    y0, m0 = int(s.jyear.iloc[0]), int(s.jmonth.iloc[0]); y1, m1 = int(s.jyear.iloc[-1]), int(s.jmonth.iloc[-1])
    grid = [add_months(y0, m0, k) for k in range(months_between((y0, m0), (y1, m1)) + 1)]
    g = pd.DataFrame(grid, columns=["jyear", "jmonth"]).merge(s, on=["jyear", "jmonth"], how="left")
    I = g.cpi_index
    g["cpi_mom"] = (I / I.shift(1) - 1) * 100
    g["cpi_p2p"] = (I / I.shift(12) - 1) * 100
    r12 = I.rolling(12, min_periods=12).mean()
    g["cpi_12m"] = (r12 / r12.shift(12) - 1) * 100
    piv = bb.pivot_table(index=["jyear", "jmonth"], columns="base_year", values="index").reset_index()
    piv.columns = [c if isinstance(c, str) else f"idx_base_{int(c)}" for c in piv.columns]
    g = g.merge(piv, on=["jyear", "jmonth"], how="left")
    # ارقام منتشرشده (نخستین انتشار در گزارش همان ماه) + جدول ماهانه پایه ۱۴۰۰ (آخرین ویرایش)
    pub = reps.rename(columns={"base_year": "report_base_year"})[["jyear", "jmonth", "file", "report_base_year", "pub_index", "pub_mom", "pub_p2p", "pub_infl_12m"]]
    g = g.merge(pub, on=["jyear", "jmonth"], how="left")
    if len(nt):
        lt = nt.sort_values(["rep_y", "rep_m"]).groupby(["jyear", "jmonth"]).tail(1)[["jyear", "jmonth", "mom", "p2p", "infl_12m"]]
        lt.columns = ["jyear", "jmonth", "pub1400_mom", "pub1400_p2p", "pub1400_12m"]
        g = g.merge(lt, on=["jyear", "jmonth"], how="left")
        for a, b in [("pub_mom", "pub1400_mom"), ("pub_p2p", "pub1400_p2p"), ("pub_infl_12m", "pub1400_12m")]:
            g[a] = g[a].fillna(g[b])
    lk = set(zip(links.link_jyear, links.link_jmonth)) if len(links) else set()
    g["link_month"] = [(a, b) in lk for a, b in zip(g.jyear, g.jmonth)]
    g["link_note"] = ""
    for _, r in links.iterrows():
        g.loc[(g.jyear == r.link_jyear) & (g.jmonth == r.link_jmonth), "link_note"] = f"پیوند پایه {int(r.old_base)} به {int(r.new_base)}"
    g["missing"] = g.cpi_index.isna()
    for k, pk in [("mom", "pub_mom"), ("p2p", "pub_p2p"), ("12m", "pub_infl_12m")]:
        g[f"diff_{k}"] = g[f"cpi_{k}"] - g[pk]
    g["jlabel"] = [f"{a}/{b:02d}" for a, b in zip(g.jyear, g.jmonth)]
    g["date"] = [jdatetime.date(int(a), int(b), 15).togregorian().isoformat() for a, b in zip(g.jyear, g.jmonth)]
    g.to_csv(os.path.join(CLEAN, "cbi_cpi_monthly.csv"), index=False)
    cmp_ = g[["jlabel", "src_base", "cpi_mom", "pub_mom", "diff_mom", "cpi_p2p", "pub_p2p", "diff_p2p", "cpi_12m", "pub_infl_12m", "diff_12m"]]
    cmp_.to_csv(os.path.join(CLEAN, "cbi_cpi_comparison.csv"), index=False)
    write_status("cbi_cpi", True, f"{g.cpi_index.notna().sum()} ماه شاخص یکپارچه پایه ۱۴۰۰ ({g.jlabel.iloc[0]}→{g.jlabel.iloc[-1]})؛ "
                 f"{len(reps)} گزارش ماهانه؛ ماه‌های پیوند: " + "، ".join(f"{int(r.link_jyear)}/{int(r.link_jmonth):02d}" for _, r in links.iterrows())
                 + f"؛ ماه‌های ناموجود: {int(g.missing.sum())}")
    return g, links, reps, bb

if __name__ == "__main__":
    g, links, reps, bb = build_monthly()
    print(links.to_string())
    print(g.tail(15).to_string())
