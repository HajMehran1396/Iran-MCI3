"""خزنده فایل‌های بانک مرکزی (cbi.ir):
  - گزیده آمارهای پولی و بانکی ماهانه (نقدینگی، پایه پولی، بدهی بخش غیردولتی) — category/2692
  - گزارش ماهانه شاخص بهای کالاها و خدمات مصرفی (CPI) — simplelist/1611
فایل‌های خام (xls/xlsx/pdf) در data/raw/cbi_monetary و data/raw/cbi_cpi ذخیره می‌شوند.
"""
import os, re, sys, time
from bs4 import BeautifulSoup
from .common import get, RAW, log, fa2en, write_status

BASE = "https://www.cbi.ir"
MONTHS = ["فروردین", "اردیبهشت", "خرداد", "تیر", "مرداد", "شهریور", "مهر", "آبان", "آذر", "دی", "بهمن", "اسفند"]

def month_index(txt):
    t = fa2en(txt).strip()
    t = t.replace("اردبیهشت", "اردیبهشت")
    t = re.sub(r"[\d\s]+$", "", t).strip()
    for i, m in enumerate(MONTHS):
        if fa2en(m) == t:
            return i + 1
    return None

def soup(url):
    get(BASE + "/")  # کوکی WAF
    r = get(url)
    return BeautifulSoup(r.content.decode("utf8", errors="ignore"), "lxml")

def links(url):
    s = soup(url)
    return [(a["href"], a.get_text(" ", strip=True)) for a in s.find_all("a", href=True)]

def kind(content):
    if content[:4] == b"%PDF": return "pdf"
    if content[:4] == b"\xd0\xcf\x11\xe0": return "xls"
    if content[:2] == b"PK": return "xlsx"
    return "html"

def download(url, dest_noext):
    for ext in ("xls", "xlsx", "pdf"):
        if os.path.exists(f"{dest_noext}.{ext}"):
            return f"{dest_noext}.{ext}"
    r = get(url)
    k = kind(r.content)
    if k == "html":
        return None
    p = f"{dest_noext}.{k}"
    open(p, "wb").write(r.content)
    return p

NAV = set()
def _nav():
    if not NAV:
        NAV.update(h for h, t in links(BASE + "/"))
    return NAV

def year_pages(category_url, pattern):
    out = {}
    for h, t in links(category_url):
        tt = fa2en(t).strip()
        if re.fullmatch(r"1[34]\d\d", tt) and re.search(pattern, h, re.I):
            out[int(tt)] = BASE + h if h.startswith("/") else h
    return out

def crawl_monetary(start_year=1388):
    outdir = os.path.join(RAW, "cbi_monetary"); os.makedirs(outdir, exist_ok=True)
    years = year_pages(BASE + "/simplelist/2692.aspx", r"(datedlist|simplelist)")
    n = 0
    for y in sorted(years):
        if y < start_year: continue
        try:
            L = links(years[y])
        except Exception as e:
            log.warning("year %s failed: %s", y, e); continue
        months = {}
        for h, t in L:
            mi = month_index(t)
            if mi and re.search(r"/(page|simplelist)/\d+\.aspx", h, re.I) and h.lower() != years[y].lower():
                months.setdefault(mi, BASE + h if h.startswith("/") else h)
        for mi, u in sorted(months.items()):
            dest = os.path.join(outdir, f"{y}_{mi:02d}")
            if any(os.path.exists(f"{dest}.{e}") for e in ("xls", "xlsx", "pdf")): n += 1; continue
            try:
                if "/simplelist/" in u.lower():
                    sub = links(u)
                    xl = [h for h, t in sub if "excel" in t.lower()]
                    pdf = [h for h, t in sub if "pdf" in t.lower()]
                    tgt = (xl or pdf or [None])[0]
                    if not tgt: continue
                    u = BASE + tgt if tgt.startswith("/") else tgt
                p = download(u, dest)
                if p: n += 1; log.info("monetary %s/%02d -> %s", y, mi, os.path.basename(p))
            except Exception as e:
                log.warning("monetary %s/%02d failed: %s", y, mi, e)
            time.sleep(0.5)
    write_status("cbi_monetary_files", n > 0, f"{n} فایل ماهانه گزیده آمار پولی دانلود/موجود")
    return n

def crawl_cpi(start_year=1395):
    outdir = os.path.join(RAW, "cbi_cpi"); os.makedirs(outdir, exist_ok=True)
    _nav()
    years = year_pages(BASE + "/simplelist/1611.aspx", r"(datedlist|simplelist)")
    n = 0
    for y in sorted(years):
        if y < start_year: continue
        try: L = links(years[y])
        except Exception as e: log.warning("cpi year %s: %s", y, e); continue
        for h, t in L:
            mi = month_index(t)
            if not mi or not re.search(r"/(page|simplelist)/\d+\.aspx", h, re.I): continue
            if (BASE + h).lower() == years[y].lower(): continue
            dest = os.path.join(outdir, f"{y}_{mi:02d}")
            if any(os.path.exists(f"{dest}.{e}") for e in ("xls", "xlsx", "pdf")): n += 1; continue
            try:
                u = BASE + h if h.startswith("/") else h
                if "/simplelist/" in u.lower():
                    sub = [x for x, tt in links(u) if re.search(r"/page/\d+\.aspx", x, re.I)]
                    sub = [x for x in sub if x not in NAV]
                    if not sub: continue
                    u = BASE + sub[0]
                p = download(u, dest)
                if p: n += 1; log.info("cpi %s/%02d -> %s", y, mi, os.path.basename(p))
            except Exception as e:
                log.warning("cpi %s/%02d failed: %s", y, mi, e)
            time.sleep(0.5)
    write_status("cbi_cpi_files", n > 0, f"{n} گزارش ماهانه CPI بانک مرکزی")
    return n

def crawl_quarterly_na():
    """سری زمانی حساب‌های ملی فصلی (پایه ۱۴۰۰ و ۱۳۹۵)."""
    outdir = os.path.join(RAW, "cbi_na"); os.makedirs(outdir, exist_ok=True)
    got = []
    for h, t in links(BASE + "/simplelist/2055.aspx"):
        if "سری زمانی" in fa2en(t) or "سری زمانی" in t:
            m = re.search(r"/page/(\d+)\.aspx", h)
            if not m: continue
            p = download(BASE + h, os.path.join(outdir, f"qna_{m.group(1)}"))
            if p: got.append((os.path.basename(p), t))
    write_status("cbi_quarterly_na", bool(got), "; ".join(f"{a}: {b}" for a, b in got))
    return got

if __name__ == "__main__":
    what = sys.argv[1:] or ["monetary", "cpi", "na"]
    if "na" in what: print(crawl_quarterly_na())
    if "cpi" in what: crawl_cpi()
    if "monetary" in what: crawl_monetary()
