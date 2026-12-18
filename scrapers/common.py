"""ابزارهای مشترک اسکرپرها: نشست HTTP با هدرهای مرورگر، مسیرها، تبدیل ارقام فارسی، تاریخ جلالی."""
import os, re, time, json, unicodedata, logging
import requests
import jdatetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
CLEAN = os.path.join(ROOT, "data", "clean")
os.makedirs(RAW, exist_ok=True); os.makedirs(CLEAN, exist_ok=True)

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/130.0 Safari/537.36")
HEADERS = {"User-Agent": UA, "Accept-Language": "fa-IR,fa;q=0.9,en;q=0.8",
           "Accept": "text/html,application/xhtml+xml,application/json,*/*;q=0.8"}

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("iran_mci")

_session = None
def session():
    global _session
    if _session is None:
        _session = requests.Session(); _session.headers.update(HEADERS)
    return _session

def get(url, retries=3, timeout=40, sleep=1.0, **kw):
    """GET با تلاش مجدد. خطا را بالا می‌اندازد اگر همه تلاش‌ها شکست بخورد."""
    last = None
    for i in range(retries):
        try:
            r = session().get(url, timeout=timeout, **kw)
            if r.status_code == 200:
                return r
            last = RuntimeError(f"HTTP {r.status_code} for {url}")
        except Exception as e:  # noqa
            last = e
        time.sleep(sleep * (i + 1))
    raise last

FA_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
def fa2en(s):
    if s is None: return s
    s = unicodedata.normalize("NFKC", str(s)).translate(FA_DIGITS)
    return s.replace("ي", "ی").replace("ك", "ک").replace("\u200c", " ").replace("\u200f", "").replace("\u202b", "").replace("\u202c", "")

def to_float(s):
    if s is None: return None
    s = fa2en(s).replace(",", "").replace("٬", "").replace("/", ".").replace("٫", ".").strip()
    s = re.sub(r"<[^>]+>", "", s)
    try: return float(s)
    except ValueError: return None

def jalali_to_greg(y, m, d=1):
    return jdatetime.date(int(y), int(m), int(d)).togregorian()

def greg_to_jalali_str(dt):
    try:
        return jdatetime.date.fromgregorian(date=dt).strftime("%Y/%m/%d")
    except Exception:
        return ""

def save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf8") as f: json.dump(obj, f, ensure_ascii=False, indent=1)

def write_status(name, ok, info):
    """ثبت وضعیت هر منبع داده در data/source_status.json تا داشبورد نشان دهد."""
    p = os.path.join(ROOT, "data", "source_status.json")
    st = {}
    if os.path.exists(p):
        try: st = json.load(open(p, encoding="utf8"))
        except Exception: st = {}
    st[name] = {"ok": bool(ok), "info": info, "updated": time.strftime("%Y-%m-%d %H:%M")}
    save_json(st, p)
