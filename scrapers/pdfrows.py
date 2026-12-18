"""استخراج سطرهای جدول از PDF با مختصات کلمات (pdftotext -bbox)."""
import re, subprocess, unicodedata, html

DIG = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")

def norm(t):
    t = unicodedata.normalize("NFKC", str(t)).translate(DIG)
    t = re.sub(r"[\u200e\u200f\u202a-\u202e\u200c\u200b\u200d]", "", t)
    return t.replace("ي", "ی").replace("ك", "ک").replace("ـ", "")

WORD = re.compile(r'<word xMin="([\d.]+)" yMin="([\d.]+)" xMax="([\d.]+)" yMax="([\d.]+)">(.*?)</word>')

def pages_words(pdf):
    out = subprocess.run(["pdftotext", "-bbox", pdf, "-"], capture_output=True).stdout.decode("utf8", "ignore")
    pages = []
    for pg in out.split("<page ")[1:]:
        ws = [(float(a), float(b), float(c), float(d), norm(html.unescape(t))) for a, b, c, d, t in WORD.findall(pg)]
        pages.append(ws)
    return pages

def rows(words, tol=3.0):
    """کلمات یک صفحه را بر اساس y به سطرها گروه می‌کند؛ هر سطر به ترتیب x صعودی (چپ به راست)."""
    ws = sorted(words, key=lambda w: (w[1] + w[3]) / 2)
    out, cur, cy = [], [], None
    for w in ws:
        y = (w[1] + w[3]) / 2
        if cy is None or abs(y - cy) <= tol:
            cur.append(w); cy = y if cy is None else (cy * (len(cur) - 1) + y) / len(cur)
        else:
            out.append((cy, sorted(cur, key=lambda z: z[0]))); cur = [w]; cy = y
    if cur: out.append((cy, sorted(cur, key=lambda z: z[0])))
    return out

NUMTOK = re.compile(r"^\(?-?\d+(?:/\d+)?-?\)?$")

def merge_tokens(ws, gap=4.0):
    """«0/ 8» یا «0 /8» را یکی می‌کند."""
    res = []
    for w in ws:
        t = w[4]
        if res:
            p = res[-1]
            if (p[4].endswith("/") and re.match(r"^\d", t) or t.startswith("/") and re.search(r"\d$", p[4])) and w[0] - p[2] < gap:
                res[-1] = (p[0], min(p[1], w[1]), w[2], max(p[3], w[3]), p[4] + t); continue
        res.append(w)
    return res

def to_num(t):
    t = t.strip("()")
    neg = t.startswith("-") or t.endswith("-")
    t = t.strip("-")
    if not re.fullmatch(r"\d+(?:/\d+)?", t): return None
    v = float(t.replace("/", "."))
    return -v if neg else v

def text_of(words):
    return " ".join(w[4] for w in words)
