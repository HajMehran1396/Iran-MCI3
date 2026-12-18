"""خزنده کامل گزارش‌های ماهانه شاخص بهای کالاها و خدمات مصرفی بانک مرکزی
صفحه مادر: https://www.cbi.ir/simplelist/1611.aspx  (همه سال‌ها ۱۳۸۱ تا امروز، همه سال‌های پایه)
خروجی: data/raw/cbi_cpi/{سال}_{ماه}.pdf  و  data/raw/cbi_cpi/manifest.csv
"""
import os, re, time, hashlib, csv
from bs4 import BeautifulSoup
from .common import get, RAW, log, fa2en, write_status

BASE = "https://www.cbi.ir"
MONTHS = ["فروردین", "اردیبهشت", "خرداد", "تیر", "مرداد", "شهریور", "مهر", "آبان", "آذر", "دی", "بهمن", "اسفند"]
OUT = os.path.join(RAW, "cbi_cpi")

def month_index(txt):
    t = fa2en(txt).replace("اردبیهشت", "اردیبهشت").replace("ماه", "").strip()
    t = re.sub(r"[\d\s]+", "", t)
    for i, m in enumerate(MONTHS):
        if m.replace(" ", "") == t: return i + 1
    return None

def page_links(url):
    r = get(url)
    s = BeautifulSoup(r.content.decode("utf8", "ignore"), "lxml")
    return [(a["href"], a.get_text(" ", strip=True)) for a in s.find_all("a", href=True)]

def absu(h): return h if h.startswith("http") else BASE + ("" if h.startswith("/") else "/") + h

def resolve_simplelist(url):
    """صفحه فهرست یک ماه: پیوندهای /page/ میان پیوند خودِ فهرست و پیوند «رویدادها» (ترتیب سند)."""
    sid = re.search(r"/(\d+)\.aspx", url).group(1)
    L = page_links(url)
    idx = [i for i, (h, t) in enumerate(L) if re.search(rf"/simplelist/{sid}\.aspx", h, re.I)]
    out = []
    if idx:
        for h, t in L[idx[-1] + 1:]:
            if "events_fa" in h.lower(): break
            if re.search(r"/page/\d+\.aspx", h, re.I) and "اینفوگرافیک" not in t: out.append(absu(h))
    pref = [u for u in out]
    return list(dict.fromkeys(pref))

def fetch_pdf(url, depth=0):
    if "/simplelist/" in url.lower():
        for u in resolve_simplelist(url):
            c = fetch_pdf(u, depth)
            if c: return c
        return None
    r = get(url, timeout=90)
    if r.content[:4] == b"%PDF": return r.content
    if depth >= 1: return None
    s = BeautifulSoup(r.content.decode("utf8", "ignore"), "lxml")
    for a in s.find_all("a", href=True):
        h = a["href"]
        if re.search(r"\.pdf($|\?)", h, re.I) or "getfile" in h.lower():
            c = fetch_pdf(absu(h), depth + 1)
            if c: return c
    return None

def crawl(start=1381, force=False):
    os.makedirs(OUT, exist_ok=True)
    get(BASE + "/")
    years = {}
    for h, t in page_links(BASE + "/simplelist/1611.aspx"):
        tt = fa2en(t).strip()
        if re.fullmatch(r"1[34]\d\d", tt) and re.search(r"(datedlist|simplelist)/\d+", h, re.I):
            years[int(tt)] = absu(h)
    man = []
    for y in sorted(years):
        if y < start: continue
        try: L = page_links(years[y])
        except Exception as e: log.warning("year %s: %s", y, e); continue
        got = {}
        for h, t in L:
            if not re.search(r"/(page|simplelist)/\d+\.aspx", h, re.I) or absu(h).lower() == years[y].lower(): continue
            mi = month_index(t)
            if mi: got.setdefault(f"{mi:02d}", (absu(h), t))
            elif re.fullmatch(r"سال\s*1[34]\d\d", fa2en(t).strip()): got.setdefault("annual", (absu(h), t))
        for key, (u, t) in sorted(got.items()):
            dest = os.path.join(OUT, f"{y}_{key}.pdf")
            if os.path.exists(dest) and not force:
                man.append([y, key, u, t, os.path.basename(dest), hashlib.md5(open(dest, "rb").read()).hexdigest(), "cached"]); continue
            try:
                c = fetch_pdf(u)
                if c:
                    open(dest, "wb").write(c)
                    man.append([y, key, u, t, os.path.basename(dest), hashlib.md5(c).hexdigest(), "downloaded"])
                    log.info("cpi %s/%s -> %s (%d KB)", y, key, os.path.basename(dest), len(c) // 1024)
                else:
                    man.append([y, key, u, t, "", "", "no_pdf"]); log.warning("no pdf %s %s", y, key)
            except Exception as e:
                man.append([y, key, u, t, "", "", f"error: {e}"]); log.warning("cpi %s/%s: %s", y, key, e)
            time.sleep(0.4)
    with open(os.path.join(OUT, "manifest.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["jyear", "key", "url", "link_text", "file", "md5", "status"]); w.writerows(man)
    n = sum(1 for m in man if m[4])
    write_status("cbi_cpi_files", n > 0, f"{n} گزارش ماهانه/سالانه CPI بانک مرکزی ({min(years)}–{max(years)})")
    return man

if __name__ == "__main__":
    import sys
    crawl(force="--force" in sys.argv)
