# -*- coding: utf-8 -*-
"""داشبورد شاخص شرایط پولی ایران — نسخه ۳ (iran_mci3)
اجرا:  python -m streamlit run app.py
"""
import os, json, base64, warnings
import numpy as np, pandas as pd
import streamlit as st
import plotly.graph_objects as go
import jdatetime
warnings.filterwarnings("ignore")

from mci.model import (build_components, standardize, combine, combine_tv, estimate_ols_infl, estimate_var, estimate_is,
                       rolling_weights, kalman_tvp_weights, bootstrap_bands, verdict,
                       inflation_measure, RATE_OPTIONS, INFL_OPTIONS, COMP_NAMES)
from mci.bonds import fit_nss, nss
from mci.fa import (fa, fnum, jl, fa_df, style, fa_hover, xcat, fa_axis, BLUE, RED, DGREEN, DORANGE, BLACK, GREY, NAVY, FONT)

ROOT = os.path.dirname(os.path.abspath(__file__))
CLEAN = os.path.join(ROOT, "data", "clean")
FONTS = os.path.join(ROOT, "static", "fonts")

st.set_page_config(page_title="شاخص شرایط پولی ایران", page_icon="🏦", layout="wide", initial_sidebar_state="expanded")

# ------------------------- قلم XB Niloofar (درون‌ساخت) و استایل راست‌به‌چپ -------------------------
@st.cache_resource
def font_css():
    out = []
    for fn, wt in [("XBNiloofarFa.woff2", 400), ("XBNiloofarFaBd.woff2", 700)]:
        p = os.path.join(FONTS, fn)
        if os.path.exists(p):
            b64 = base64.b64encode(open(p, "rb").read()).decode()
            out.append(f"@font-face{{font-family:'XB Niloofar';src:url(data:font/woff2;base64,{b64}) format('woff2'),"
                       f"url('app/static/fonts/{fn}') format('woff2');font-weight:{wt};font-style:normal;font-display:block;}}")
    return "\n".join(out)

st.markdown("<style>" + font_css() + """
html, body, .stApp, .stMarkdown, p, div, span, label, h1, h2, h3, h4, h5, li, td, th, input, textarea, button, select, summary,
[data-testid="stMetricValue"], [data-testid="stMetricLabel"], .stTabs button p, [data-baseweb="select"] *, [data-baseweb="popover"] * {
  font-family: 'XB Niloofar', Tahoma, sans-serif !important; }
.stApp { font-size: 17px; }
[data-testid="stIconMaterial"], [data-testid="stExpanderIcon"], .material-symbols-rounded, .material-icons,
span[class*="material-symbols"], [data-testid="stSidebarCollapseButton"] span, [data-testid="stExpandSidebarButton"] span {
  font-family: 'Material Symbols Rounded' !important; }
.main .block-container, .stMarkdown, .stAlert, [data-testid="stMetric"], .stTabs, .stRadio, .stSelectbox, .stCheckbox,
.stExpander, [data-testid="stCaptionContainer"], [data-testid="stWidgetLabel"], .stMultiSelect, .stSelectSlider label {
  direction: rtl; text-align: right; }
/* نوار کناری: باریک‌تر از نسخه ۲ (۳۶۵ به‌جای ۴۷۰ پیکسل) و قابل تغییر عرض با کشیدن لبه */
section[data-testid="stSidebar"] { width: var(--sbw, 365px) !important; min-width: 240px !important; max-width: 70vw !important; }
[data-testid="stSidebarResizeHandle"], div:has(> [data-testid="stSidebarResizeHandle"]) { display: none !important; }
#mci-sb-handle { position: fixed; }
#mci-sb-handle { position: absolute; top: 0; width: 10px; height: 100%; cursor: col-resize; z-index: 1000; background: transparent; }
#mci-sb-handle:hover, #mci-sb-handle.active { background: rgba(31,119,180,0.35); }

section[data-testid="stSidebar"] [data-testid="stSidebarContent"], section[data-testid="stSidebar"] .stMarkdown,
section[data-testid="stSidebar"] label, section[data-testid="stSidebar"] p, section[data-testid="stSidebar"] summary,
section[data-testid="stSidebar"] [data-baseweb="select"] { direction: rtl; text-align: right; }
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] { padding-right: 1.2rem; padding-left: 1.2rem; }
[data-testid="stSlider"] [data-baseweb="slider"] { direction: ltr; }
[data-testid="stTickBarMin"], [data-testid="stTickBarMax"], [data-testid="stSliderThumbValue"] { font-family: 'XB Niloofar' !important; }
.stTabs [data-baseweb="tab-list"] { direction: rtl; gap: 6px; flex-wrap: wrap; }
.stTabs [data-baseweb="tab"] p { font-size: 1.08rem; font-weight: 700; }
.js-plotly-plot, .plotly, .stDataFrame, [data-testid="stDataFrame"] { direction: ltr; }
[data-testid="stMetricValue"] { direction: rtl; text-align: right; }
[data-testid="stMetricValue"], [data-testid="stMetricValue"] > div, [data-testid="stMetricValue"] p {
  font-size: 1.45rem !important; line-height: 1.5 !important; white-space: nowrap !important; overflow: visible !important; text-overflow: clip !important; }
[data-testid="stMetricLabel"] p { font-size: 0.95rem !important; white-space: nowrap !important; }
/* فرمول‌ها با قلم‌های اصلی KaTeX (Computer Modern) مثل محیط LaTeX؛ مستثنا از قلم XB Niloofar */
.katex, .katex-display { direction: ltr; unicode-bidi: isolate; }
.katex, .katex .base, .katex .strut { font-family: KaTeX_Main, 'Times New Roman', serif !important; font-style: normal; }
.katex .textrm, .katex .mathit, .katex .mathbf, .katex .mainrm, .katex .mathrm, .katex .text { font-family: KaTeX_Main, 'Times New Roman', serif !important; }
.katex .mathnormal, .katex .boldsymbol { font-family: KaTeX_Math, 'Times New Roman', serif !important; }
.katex .mathit, .katex .mathnormal, .katex .boldsymbol { font-style: italic !important; }
.katex .mathbf, .katex .boldsymbol { font-weight: 700 !important; }
.katex .amsrm, .katex .mathbb, .katex .textbb { font-family: KaTeX_AMS, 'Times New Roman', serif !important; }
.katex .mathcal { font-family: KaTeX_Caligraphic, 'Times New Roman', serif !important; }
.katex .mathfrak, .katex .textfrak { font-family: KaTeX_Fraktur, 'Times New Roman', serif !important; }
.katex .mathscr, .katex .textscr { font-family: KaTeX_Script, 'Times New Roman', serif !important; }
.katex .mathsf, .katex .textsf, .katex .textsf, .katex .textboldsf, .katex .textitsf { font-family: KaTeX_SansSerif, sans-serif !important; }
.katex .mathtt, .katex .texttt { font-family: KaTeX_Typewriter, monospace !important; }
.katex .delimsizing.size1, .katex .op-symbol.small-op { font-family: KaTeX_Size1, 'Times New Roman', serif !important; }
.katex .delimsizing.size2, .katex .op-symbol.large-op { font-family: KaTeX_Size2, 'Times New Roman', serif !important; }
.katex .delimsizing.size3 { font-family: KaTeX_Size3, 'Times New Roman', serif !important; }
.katex .delimsizing.size4 { font-family: KaTeX_Size4, 'Times New Roman', serif !important; }
.katex .delimsizing.mult .delim-size1 > span { font-family: KaTeX_Size1, 'Times New Roman', serif !important; }
.katex .delimsizing.mult .delim-size4 > span { font-family: KaTeX_Size4, 'Times New Roman', serif !important; }
.katex .mord.text, .katex .mord.text .mord { font-family: 'XB Niloofar', Tahoma, sans-serif !important; }
.katex-display { text-align: center; margin: .5em 0 !important; }
.katex { font-size: 1.2em; }
h4 { margin-top: 1.1rem; }
.verdict {border-radius: 14px; padding: 18px 22px; color: white; font-size: 1.45rem; font-weight: 700; margin-bottom: 8px;}
.v-tight {background: linear-gradient(135deg,#b71c1c,#d62728);} .v-loose {background: linear-gradient(135deg,#004d00,#2e7d32);}
.v-neutral {background: linear-gradient(135deg,#37474f,#78909c);} .v-na {background:#9e9e9e;}
.card {background:#f7f9fc;border:1px solid #e3e8f0;border-radius:12px;padding:14px 16px;margin-bottom:10px;direction:rtl;text-align:justify;line-height:2;}
.small {font-size:0.95rem;color:#555;}
/* باکس‌های توضیحی زیر نمودارها */
[class*="st-key-box"] { background: linear-gradient(180deg,#f8fbff 0%,#f2f6fc 100%); border: 1px solid #cfdcef !important;
  border-right: 5px solid #1f77b4 !important; border-radius: 12px; padding: 6px 18px 4px 18px; margin: 4px 0 22px 0; }
[class*="st-key-box"] p, [class*="st-key-box"] li { text-align: justify; line-height: 2.05; font-size: 1.04rem; }
[class*="st-key-boxsrc"] { border-right-color: #006400 !important; background: linear-gradient(180deg,#f8fcf8 0%,#f1f7f1 100%); }
[class*="st-key-boxw"] { border-right-color: #ff8c00 !important; background: #fffdf8; }
.boxtitle { font-weight: 700; font-size: 1.12rem; color: #0d3b66; margin-bottom: 2px; }
</style>""", unsafe_allow_html=True)

COLORS = {"c_rate": BLUE, "c_rer": RED, "c_m2": DGREEN, "f_spread": "#6a1b9a", "f_stock": "#00838f",
          "f_bubble": DORANGE, "f_credit": "#5d4037"}

# ------------------------- دستگیرهٔ تغییر عرض نوار کناری (کشیدن لبه) -------------------------
st.html("""<script>
(function () {
  const W = window.parent, D = W.document, KEY = "iran_mci3_sidebar_w", DEF = 365, MIN = 250;
  function sb() { return D.querySelector('section[data-testid="stSidebar"]'); }
  function apply(w) {
    const s = sb(); if (!s) return;
    w = Math.max(MIN, Math.min(Math.round(W.innerWidth * 0.7), Math.round(w)));
    s.style.setProperty("--sbw", w + "px");
    const h = D.getElementById("mci-sb-handle");
    if (h) { const r = s.getBoundingClientRect(); h.style.left = (r.right - 5) + "px"; }
    W.dispatchEvent(new Event("resize"));
  }
  function setup() {
    const s = sb(); if (!s) return;
    let h = D.getElementById("mci-sb-handle");
    if (!h) {
      h = D.createElement("div"); h.id = "mci-sb-handle"; h.title = "برای تغییر عرض بکشید";
      D.body.appendChild(h);
      let startX = 0, startW = 0, drag = false;
      h.addEventListener("mousedown", (e) => {
        drag = true; startX = e.clientX; startW = s.getBoundingClientRect().width;
        h.classList.add("active"); D.body.style.userSelect = "none"; e.preventDefault();
      });
      D.addEventListener("mousemove", (e) => {
        if (!drag) return;
        const rtl = W.getComputedStyle(s.parentElement).flexDirection === "row-reverse";
        const d = rtl ? (startX - e.clientX) : (e.clientX - startX);
        apply(startW + d);
      });
      D.addEventListener("mouseup", () => {
        if (!drag) return; drag = false; h.classList.remove("active"); D.body.style.userSelect = "";
        try { W.localStorage.setItem(KEY, String(Math.round(sb().getBoundingClientRect().width))); } catch (e) {}
      });
      h.addEventListener("dblclick", () => { apply(DEF); try { W.localStorage.setItem(KEY, String(DEF)); } catch (e) {} });
      let saved = DEF; try { saved = parseInt(W.localStorage.getItem(KEY) || DEF, 10) || DEF; } catch (e) {}
      apply(saved);
    }
    const collapsed = s.getAttribute("data-collapsed") === "true" || s.getBoundingClientRect().width < 50;
    h.style.display = collapsed ? "none" : "block";
    if (!collapsed) { const r = s.getBoundingClientRect(); h.style.left = (r.right - 5) + "px"; }
  }
  if (!W.__mciSbTimer) { W.__mciSbTimer = W.setInterval(setup, 400); }
  setup();
})();
</script>""", unsafe_allow_javascript=True)

# ------------------------- داده -------------------------
def _jparts(d):
    j = jdatetime.date.fromgregorian(date=d.date()); return j.year, j.month, j.day

def _data_stamp():
    return tuple(int(os.path.getmtime(os.path.join(CLEAN, f))) for f in sorted(os.listdir(CLEAN)) if f.endswith((".csv", ".json")))

@st.cache_data(show_spinner=False)
def load(stamp=None):
    P = pd.read_csv(os.path.join(CLEAN, "panel_monthly.csv"), parse_dates=["date"])
    wp = os.path.join(CLEAN, "panel_weekly.csv")
    W = pd.read_csv(wp, parse_dates=["date"]) if os.path.exists(wp) else None
    Y = pd.read_csv(os.path.join(CLEAN, "bond_ytm_daily.csv"), parse_dates=["date", "maturity"])
    if "outlier" in Y: Y = Y[~Y.outlier.astype(bool)].copy()   # بازده‌های پرت (کنترل کیفیت در mci/build.py)
    ud = pd.Series(Y.date.unique())
    jm = {d: _jparts(d) for d in ud}
    Y["jy"] = Y.date.map(lambda d: jm[d][0]); Y["jm"] = Y.date.map(lambda d: jm[d][1])
    st_ = json.load(open(os.path.join(ROOT, "data", "source_status.json"), encoding="utf8"))
    C = pd.read_csv(os.path.join(CLEAN, "cbi_cpi_monthly.csv"))
    L = pd.read_csv(os.path.join(CLEAN, "cbi_cpi_links.csv"))
    mv = os.path.join(CLEAN, "cbi_monetary_validation.csv")
    MV = pd.read_csv(mv) if os.path.exists(mv) else None
    gp = os.path.join(CLEAN, "rate_gap_report.json")
    G = json.load(open(gp)) if os.path.exists(gp) else {}
    return P, W, Y, st_, C, L, MV, G

P_all, W_all, Y_all, STATUS, CPI, LINKS, MONVAL, GAPS = load(_data_stamp())

def box(key, title=None):
    c = st.container(border=True, key=key)
    if title: c.markdown(f"<div class='boxtitle'>{title}</div>", unsafe_allow_html=True)
    return c

def sel_slider(where, label, lo, hi, step, value, nd=2, **kw):
    opts = [round(x, 6) for x in np.arange(lo, hi + step / 2, step)]
    value = min(opts, key=lambda o: abs(o - value))
    return where.select_slider(label, options=opts, value=value, format_func=lambda v: fnum(v, nd), **kw)

# ------------------------- نوار کناری -------------------------
sb = st.sidebar
sb.markdown("## ⚙️ تنظیمات شاخص")
rate = sb.selectbox("📌 معیار نرخ بهره اسمی", list(RATE_OPTIONS), format_func=lambda k: fa(RATE_OPTIONS[k]), index=0)
known_only = sb.checkbox("فقط ارادهایی که نرخ کوپنشان معلوم است", value=True,
                         help="کوپن ارادهای فعال از بازده تا سررسید پایگاه ره‌آورد ۳۶۵ استخراج شده؛ کوپن ارادهای سررسیدشده «فرضی» (از نزدیک‌ترین نماد) است.")
infl = sb.selectbox("📌 معیار تورم انتظاری", list(INFL_OPTIONS), format_func=lambda k: fa(INFL_OPTIONS[k]), index=0)
fx_window, fx_smooth = 1, 1
if infl == "fx_implied":
    fx_window = sb.select_slider("افق تغییر نرخ ارز (ماه)", [1, 3, 6, 12], value=1, format_func=fa)
    fx_smooth = sb.select_slider("هموارسازی (میانگین متحرک، ماه)", [1, 3, 6], value=3, format_func=fa)
with sb.expander("📌 تنظیمات بیشتر", expanded=False):
    rate_gap = st.radio("شکاف نرخ حقیقی نسبت به", ["fixed", "trend"], format_func=lambda x: "نرخ خنثی ثابت r*" if x == "fixed" else "روند نرخ حقیقی")
    rstar = sel_slider(st, "r* (درصد)", -10.0, 10.0, 0.5, 0.0, nd=1) if rate_gap == "fixed" else 0.0
    trend_method = st.radio("روش روند (برای ارز حقیقی، نقدینگی)", ["hp", "rolling"],
                            format_func=lambda x: fa("فیلتر HP (λ=14400)") if x == "hp" else "میانگین متحرک ۳۶ماهه")
    rer_mode = st.radio("جزء ارز حقیقی", ["gap", "chg12"], format_func=lambda x: "انحراف از روند" if x == "gap" else "تغییر ۱۲ماهه")
    w_free = sel_slider(st, "وزن نرخ ارز بازار آزاد در شاخص نرخ ارز ترکیبی", 0.0, 1.0, 0.05, 0.6,
                        help="سهم تقریبی تجارتی که با نرخ بازار آزاد انجام می‌شود. ۱ یعنی فقط بازار آزاد.")
sb.markdown("---")
wmode = sb.radio("🎚️ روش وزن‌دهی", ["manual", "estimated"], format_func=lambda x: "دستی" if x == "manual" else "تخمینی (اقتصادسنجی)")
cols = ["c_rate", "c_rer", "c_m2"]
est_method, h, lags, nonneg = "ols", 12, 3, "abs"
if wmode == "manual":
    w1 = sel_slider(sb, "وزن نرخ بهره حقیقی", 0.0, 1.0, 0.05, 0.4)
    w2 = sel_slider(sb, "وزن نرخ ارز حقیقی", 0.0, 1.0, 0.05, 0.3)
    w3 = sel_slider(sb, "وزن نقدینگی حقیقی", 0.0, 1.0, 0.05, 0.3)
    s_ = (w1 + w2 + w3) or 1
    manual_w = {"c_rate": w1 / s_, "c_rer": w2 / s_, "c_m2": w3 / s_}
else:
    est_method = sb.selectbox("مدل", ["ols", "var", "is"], format_func=lambda x: {
        "ols": "کالیبره با تورم آتی (OLS روی وقفه‌ها)", "var": "VAR و تابع واکنش تجمعی تورم", "is": "معادله IS (رشد تولید بدون نفت، فصلی)"}[x])
    if est_method != "is":
        h = sb.select_slider("افق تورم آتی (ماه)", [6, 9, 12], value=12, format_func=fa)
    lags = sb.select_slider("تعداد وقفه‌ها", [1, 2, 3, 4, 5, 6], value=3 if est_method == "ols" else 2, format_func=fa)
    nonneg = sb.radio("قید علامت وزن‌ها", ["abs", "clip", "raw"], format_func=lambda x: {
        "abs": "اندازه اثر |β| با علامت نظری (پیش‌فرض)", "clip": "حذف اجزای با علامت خلاف نظریه", "raw": "بدون قید (−β خام)"}[x])
tvp = sb.selectbox("⏳ وزن‌های متغیر در زمان", ["none", "rolling", "kalman"],
                   format_func=lambda x: {"none": "ثابت", "rolling": "پنجره غلتان ۶۰ماهه", "kalman": "TVP با فیلتر کالمن"}[x])
do_boot = sb.checkbox("نوار عدم قطعیت (بوت‌استرپ ۲۰۰ تکرار)", value=True)
sb.markdown("---")
band = sel_slider(sb, "آستانه خنثی (± انحراف معیار)", 0.25, 1.0, 0.05, 0.5)
labs_all = P_all["jlabel"].tolist()
start_label = sb.selectbox("شروع نمونه", labs_all, index=labs_all.index("1395/01") if "1395/01" in labs_all else 0, format_func=fa)

P = P_all[P_all.date >= P_all.loc[P_all.jlabel == start_label, "date"].iloc[0]].reset_index(drop=True)
rate_col = rate + ("_known" if known_only and rate.startswith("arad") and rate + "_known" in P else "")
Pm = P.copy(); Pm[rate] = P[rate_col]

# ------------------------- محاسبات -------------------------
@st.cache_data(show_spinner=False)
def compute(Pm, rate, infl, rstar, rate_gap, trend_method, w_free, fx_window, fx_smooth, rer_mode):
    D = build_components(Pm, rate, infl, rstar, rate_gap, trend_method, w_free, fx_window, fx_smooth, rer_mode=rer_mode)
    Z = standardize(D, ["c_rate", "c_rer", "c_m2", "f_spread", "f_stock", "f_bubble", "f_credit"])
    return D, Z

D, Z = compute(Pm, rate, infl, rstar, rate_gap, trend_method, w_free, fx_window, fx_smooth, rer_mode)

est = None
if wmode == "manual":
    weights = manual_w
else:
    with st.spinner("در حال تخمین وزن‌ها..."):
        if est_method == "ols": est = estimate_ols_infl(Pm, Z, cols, h, lags, nonneg)
        elif est_method == "var": est = estimate_var(Pm, Z, cols, h, lags, nonneg)
        else: est = estimate_is(Pm, Z, cols, lags, nonneg)
    if est is None or "weights" not in est:
        st.sidebar.error("تخمین ممکن نشد (داده کافی نیست)؛ وزن‌های پیش‌فرض ۰/۴، ۰/۳ و ۰/۳ به کار رفت.")
        weights = {"c_rate": 0.4, "c_rer": 0.3, "c_m2": 0.3}
    else:
        weights = {k: float(v) for k, v in est["weights"].items()}

mci, ncomp = combine(Z, weights)
Wt = None
if tvp != "none":
    with st.spinner("وزن‌های متغیر در زمان..."):
        Wt = rolling_weights(Pm, Z, cols, h=12, window=60, nonneg="abs") if tvp == "rolling" else kalman_tvp_weights(Pm, Z, cols, h=12, nonneg="abs")[0]
    mci = combine_tv(Z, Wt).combine_first(mci)
D["MCI"] = mci; D["ncomp"] = ncomp

INDEX = "MCI"

bands = None
if do_boot and wmode == "estimated" and est_method == "ols" and tvp == "none":
    @st.cache_data(show_spinner=False)
    def _boot(Pm, Z, h, lags, nonneg):
        return bootstrap_bands(Pm, Z, cols, "ols", h=h, lags=lags, B=200, nonneg=nonneg)
    with st.spinner("بوت‌استرپ..."):
        bands, bw = _boot(Pm, Z, h, lags, nonneg)
elif do_boot:
    st.sidebar.caption("نوار عدم قطعیت بوت‌استرپ فقط برای وزن‌دهی «تخمینی» با مدل OLS و وزن ثابت نمایش داده می‌شود.")

D["X"] = D.jlabel.map(fa)
X = D["X"].tolist()

# ------------------------- سربرگ -------------------------
st.markdown("# 🏦 داشبورد شاخص شرایط پولی ایران")
st.markdown(f"<div class='small'>معیار نرخ: <b>{fa(RATE_OPTIONS[rate])}</b> · تورم انتظاری: <b>{fa(INFL_OPTIONS[infl])}</b> · "
            f"وزن‌دهی: <b>{'دستی' if wmode=='manual' else 'تخمینی'}</b> · علامت: مثبت = انقباضی، منفی = انبساطی</div>", unsafe_allow_html=True)

valid = D.dropna(subset=[INDEX])
last = valid.iloc[-1] if len(valid) else None

def spoken(x, nd=2):
    """عدد با علامت گفتاری فارسی: منفی ۰/۴۹، مثبت ۰/۴۹، صفر."""
    r = round(float(x), nd)
    if r == 0: return "صفر"
    return ("منفی " if r < 0 else "مثبت ") + "\u2066" + fnum(abs(r), nd) + "\u2069"

def vbox(x, title):
    v = verdict(x, band); cls = {"انقباضی": "v-tight", "انبساطی": "v-loose", "خنثی": "v-neutral"}.get(v, "v-na")
    return f"<div class='verdict {cls}'>{fa(title)}: {v} <span style='font-size:1.05rem;opacity:.92'>({fnum(x, 2, sign=True)} انحراف معیار)</span></div>"

tabs = st.tabs(["خلاصه مدیریتی", "اجزای شاخص", "نرخ‌های بهره و منحنی بازده تا سررسید", "وزن‌ها و مدل", "داده‌ها و منابع"])

def shade_regimes(fig):
    fig.add_hrect(y0=band, y1=5, fillcolor=RED, opacity=0.05, line_width=0)
    fig.add_hrect(y0=-5, y1=-band, fillcolor=DGREEN, opacity=0.05, line_width=0)
    fig.add_hline(y=band, line_dash="dot", line_color=RED)
    fig.add_hline(y=-band, line_dash="dot", line_color=DGREEN)
    fig.add_hline(y=0, line_color="#999")

def sline(x, y, name, color, width=2.2, dash=None, **kw):
    return go.Scatter(x=x, y=y, name=name, mode="lines", line=dict(color=color, width=width, dash=dash), connectgaps=False, **kw)

def add_sbar(fig, x, y, name, pos=BLUE, neg=RED, **kw):
    """میله‌های مثبت آبی و منفی قرمز؛ نماد راهنما با رنگ آبی."""
    y = pd.Series(np.asarray(y, float))
    fig.add_trace(go.Bar(x=x, y=y, name=name, marker_color=np.where(y >= 0, pos, neg), marker_line_width=0,
                         legendgroup=name, showlegend=False, **kw))
    fig.add_trace(go.Bar(x=[x[0]], y=[None], name=name, marker_color=pos, legendgroup=name, showlegend=True, hoverinfo="skip"))
    fig.update_layout(barmode="overlay")

def show(fig, nd=1, unit="", h=420, ytitle=None, y2title=None, xtitle=None, labels=None, yaxes=("y",), yrange=None, legend=True, hover="x unified", key=None, xnum=False):
    if hover: fa_hover(fig, nd, unit)
    style(fig, h, ytitle=ytitle, y2title=y2title, xtitle=xtitle, yaxes=yaxes, yrange=yrange, legend=legend, hover=hover or False)
    if labels is not None: xcat(fig, labels)
    if xnum: fa_axis(fig, "x")
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False}, key=key)

YBOT, YTOP = -3.2, 3.6   # محدودهٔ عمودی نمودار روند (فضای کافی برای برچسب رویدادها)
EVENTS = [("1397/02", "خروج آمریکا از برجام"), ("1398/08", "جهش قیمت بنزین"), ("1399/01", "کرونا"),
          ("1401/06", "شروع کنترل مقداری ترازنامه")]

# ======================= تب ۱: خلاصه مدیریتی =======================
with tabs[0]:
    if last is None:
        st.error("با تنظیمات فعلی شاخص قابل محاسبه نیست.")
    else:
        c1, c2 = st.columns([1.4, 1])
        with c1:
            st.markdown(vbox(last[INDEX], f"آخرین وضعیت ({last.jlabel})"), unsafe_allow_html=True)
            miss = [COMP_NAMES[c] for c in cols if pd.isna(Z.loc[last.name, c])]
            if miss:
                st.info("در این ماه این جزء(ها) هنوز منتشر نشده و وزن بقیه بازنرمال شده است: " + "، ".join(miss))
        with c2:
            k1, k2, k3 = st.columns(3)
            k1.metric("نرخ اسمی", fnum(last.i_nominal, 1, pct=True))
            k2.metric("تورم انتظاری", fnum(last.pi_e, 1, pct=True))
            k3.metric("نرخ حقیقی", fnum(last.real_rate, 1, sign=True, pct=True))
        st.markdown(f"#### روند شاخص شرایط پولی")
        fig = go.Figure()
        if bands is not None and INDEX == "MCI":
            b = bands.reindex(D.index)
            fig.add_trace(go.Scatter(x=X, y=b.hi, line=dict(width=0), showlegend=False, hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=X, y=b.lo, fill="tonexty", fillcolor="rgba(31,119,180,0.15)", line=dict(width=0),
                                     name="باند ۹۰ درصدی بوت‌استرپ", hoverinfo="skip"))
        fig.add_trace(sline(X, D[INDEX], INDEX, BLACK, 3))
        for c in cols:
            fig.add_trace(sline(X, Z[c], COMP_NAMES[c], COLORS[c], 1.2, opacity=0.6, visible="legendonly"))
        shade_regimes(fig)
        for jlab, txt in EVENTS:
            if (D.jlabel == jlab).any():
                fig.add_vline(x=fa(jlab), line_dash="dash", line_color="#888")
                # برچسب عمودی که از بالای محدودهٔ نمودار به پایین کشیده می‌شود تا همیشه داخل کادر بماند
                fig.add_annotation(x=fa(jlab), y=YTOP - 0.08, yanchor="top", xanchor="center", xshift=9, text=txt,
                                   showarrow=False, textangle=-90, font=dict(size=13, family=FONT),
                                   bgcolor="rgba(255,255,255,0.6)")
        show(fig, 2, h=640, ytitle="انحراف معیار", labels=X, yrange=(YBOT, YTOP))
        st.caption("بالای خط‌چین قرمز: انقباضی؛ زیر خط‌چین سبز: انبساطی.")

        st.markdown("### 🔎 حکم برای یک بازه دلخواه")
        labs = valid.jlabel.tolist()
        a, b_ = st.columns(2)
        s_lab = a.selectbox("از ماه", labs, index=max(0, len(labs) - 12), format_func=fa)
        e_lab = b_.selectbox("تا ماه", labs, index=len(labs) - 1, format_func=fa)
        seg = valid[(valid.date >= valid.loc[valid.jlabel == s_lab, "date"].iloc[0]) & (valid.date <= valid.loc[valid.jlabel == e_lab, "date"].iloc[0])]
        if len(seg):
            m_ = seg[INDEX].mean()
            st.markdown(vbox(m_, f"میانگین {s_lab} تا {e_lab}"), unsafe_allow_html=True)
            sh = seg[INDEX].apply(lambda x: verdict(x, band)).value_counts(normalize=True) * 100
            cc = st.columns(4)
            cc[0].metric("ماه‌های انقباضی", fnum(sh.get("انقباضی", 0), 0, pct=True)); cc[1].metric("ماه‌های خنثی", fnum(sh.get("خنثی", 0), 0, pct=True))
            cc[2].metric("ماه‌های انبساطی", fnum(sh.get("انبساطی", 0), 0, pct=True)); cc[3].metric("تغییر شاخص در بازه", fnum(seg[INDEX].iloc[-1] - seg[INDEX].iloc[0], 2, sign=True))
            contrib = {c: (Z.loc[seg.index, c] * weights[c]).mean() for c in cols}
            st.markdown("#### سهم هر جزء در میانگین بازه (وزن × z)")
            f = go.Figure()
            for c in cols:
                f.add_trace(go.Bar(x=[contrib[c]], y=[COMP_NAMES[c]], orientation="h", name=COMP_NAMES[c], marker_color=COLORS[c],
                                   customdata=[fnum(contrib[c], 2, sign=True)], hovertemplate="%{customdata}<extra></extra>"))
            style(f, 260, xtitle="انحراف معیار", yaxes=(), hover="closest")
            fa_axis(f, "x"); f.update_yaxes(showticklabels=False)
            st.plotly_chart(f, width="stretch")
            drivers = sorted(contrib.items(), key=lambda kv: -abs(kv[1]))
            st.markdown(f"**تفسیر خودکار:** در بازه {fa(s_lab)} تا {fa(e_lab)} شاخص به‌طور میانگین معادل **{spoken(m_)}** انحراف معیار و موضع **{verdict(m_, band)}** بوده است. "
                        f"بیشترین اثر را «{COMP_NAMES[drivers[0][0]]}» (**{spoken(drivers[0][1])}**) و پس از آن «{COMP_NAMES[drivers[1][0]]}» (**{spoken(drivers[1][1])}**) داشته است.")
        st.markdown("<div class='small'>روش: هر جزء استاندارد (z-score) می‌شود و با وزن‌ها جمع می‌شود؛ اگر جزئی در ماهی موجود نباشد، وزن‌ها روی اجزای موجود بازنرمال می‌شوند. "
                    "مرز ±آستانه برای تشخیص سه ناحیهٔ انقباضی، خنثی و انبساطی به کار می‌رود.</div>", unsafe_allow_html=True)

# ======================= تب ۲: اجزای شاخص =======================
with tabs[1]:
    # ---------- ۱) نرخ بهره حقیقی ----------
    st.markdown("#### ۱) نرخ بهره حقیقی")
    f = go.Figure()
    f.add_trace(sline(X, D.i_nominal, "نرخ اسمی", DGREEN))
    f.add_trace(sline(X, D.pi_e, "تورم انتظاری", DORANGE))
    add_sbar(f, X, D.real_rate, "نرخ حقیقی", opacity=0.85)
    show(f, 1, h=430, ytitle="درصد", labels=X)
    with box("box_real", "نرخ بهرهٔ حقیقی"):
        st.markdown("اگر نرخ بهرهٔ اسمی برابر $i$ (بازده اوراق دولتی یا نرخ بازار بین بانکی) و تورم انتظاری برابر $\\pi^{e}$ "
                    "(بر اساس معیار انتخابی تورم انتظاری) باشد، آنگاه نرخ بهرهٔ حقیقی از رابطهٔ زیر محاسبه می‌شود:")
        st.latex(r"r_t=\ln\left(1+i_t\right)-\ln\left(1+\pi^{e}_t\right)")
        st.markdown("اگر نرخ حقیقی $r$ از نرخ خنثی $r^{*}$ (یا از روند خود) بالاتر باشد، هزینهٔ حقیقی پول بالاست و موضع سیاست پولی **انقباضی** است. "
                    "منظور از «درون‌یابی در ۳۶۵ روز» این است که چون معمولاً هیچ ورقه‌ای دقیقاً ۳۶۵ روز تا سررسیدش باقی نمانده است، "
                    "نرخ یکسالهٔ «فرضی» با درون‌یابی میان بازده تا سررسید اوراقی که سررسیدشان در دو طرف ۳۶۵ روز قرار دارد تخمین زده می‌شود.")
    with box("boxsrc_data", "منابع داده و تعریف معیارهای تورم انتظاری"):
        st.markdown("""
- داده‌های اوراق بدهی دولتی از سامانهٔ معاملات فرابورس ایران گردآوری شده است. اوراق خزانهٔ اسلامی (اخزا) از مهر ۱۳۹۴ و اوراق مرابحهٔ عام دولت (اراد) از اسفند ۱۳۹۸ در دسترس است. برای اوراق اراد، در دوره‌هایی که اطلاعات کوپن در سامانهٔ فرابورس در دسترس نبود، از داده‌های پایگاه ره‌آورد ۳۶۵ استفاده شده است.
- برای نرخ بازار بین بانکی از داده‌های بانک مرکزی جمهوری اسلامی ایران استفاده شده است.
- داده‌های تورم به‌صورت ماهانه از گزارش‌های شاخص بهای کالاها و خدمات مصرفی منتشرشدهٔ بانک مرکزی جمهوری اسلامی ایران استخراج شده است. منظور از **تورم ماهانهٔ سالانه‌شده (میانگین متحرک سه‌ماهه)** این است که ابتدا میانگین نرخ تورم ماهانهٔ سه ماه اخیر، $\\bar{\\pi}_m$، محاسبه و سپس با رابطهٔ زیر به نرخ سالانه تبدیل می‌شود:""")
        st.latex(r"\pi^{\mathrm{ann}}=\left(1+\bar{\pi}_m\right)^{12}-1")
        st.markdown("""
  این معیار نشان می‌دهد اگر قیمت‌ها در دوازده ماه آینده با همان سرعت سه ماه اخیر افزایش یابند، تورم سالانه چقدر خواهد بود. برخلاف تورم نقطه‌به‌نقطه که تغییر قیمت‌ها را در کل دوازده ماه گذشته منعکس می‌کند، این معیار شتاب جاری تورم را نشان می‌دهد و تغییر روند قیمت‌ها را زودتر آشکار می‌کند.
- منظور از **تورم دوازده‌ماهه**، درصد تغییر میانگین شاخص قیمت در دوازده ماه اخیر نسبت به میانگین دوازده ماه قبل از آن است. این معیار سطح متوسط قیمت‌ها را در یک سال کامل با سال قبل مقایسه می‌کند.
- منظور از **تورم ضمنی نرخ ارز**، نرخ رشد سالانه‌شدهٔ دلار بازار آزاد (با داده‌های شبکهٔ اطلاع‌رسانی طلا و ارز) است. برای محاسبهٔ آن، نسبت نرخ دلار در ماه جاری به نرخ آن در چند ماه قبل (پنجرهٔ قابل تنظیم) محاسبه و به مقیاس سالانه تبدیل می‌شود و در صورت نیاز، نتیجه با میانگین متحرک هموار می‌شود.
- داده‌های تورم از گزارش‌های ماهانهٔ بانک مرکزی استخراج و به روش زنجیره‌ای به پایهٔ ۱۴۰۰ پیوند داده شده‌اند.
""")

    # ---------- ۲) نرخ ارز حقیقی ----------
    st.markdown("#### ۲) نرخ ارز حقیقی")
    f = go.Figure()
    f.add_trace(sline(X, Pm.usd_free, "دلار آزاد", DORANGE))
    f.add_trace(sline(X, Pm.usd_nima, "دلار نیما یا مرکز مبادله", DGREEN))
    f.add_trace(sline(X, D.rer_gap, "تقویت یا تضعیف حقیقی ریال نسبت به روند", RED, 2.2, yaxis="y2"))
    f.update_layout(yaxis2=dict(overlaying="y", side="right", showgrid=False, zeroline=True, zerolinecolor="#ccc"),
                    yaxis=dict(side="left"))
    fa_hover(f, 0)
    f.data[2].customdata = [fnum(v, 1) for v in D.rer_gap]
    style(f, 440, ytitle="ریال", y2title="درصد")
    fa_axis(f, "y", nd=0)
    f.update_layout(margin=dict(l=10, r=60, t=60, b=10))
    xcat(f, X)
    st.plotly_chart(f, width="stretch")
    with box("box_rer", "نرخ ارز حقیقی"):
        st.markdown("اگر ترکیب وزنی نرخ ارز اسمی بازار آزاد و مرکز مبادله برابر $S$، شاخص قیمت آمریکا برابر $\mathrm{CPI}^{\mathrm{US}}$ و شاخص قیمت ایران برابر $\mathrm{CPI}^{\mathrm{IR}}$ باشد، "
                    "آنگاه نرخ ارز حقیقی از رابطهٔ زیر محاسبه می‌شود و تقویت یا تضعیف حقیقی ریال نسبت به روند، انحراف آن از روند خود است:")
        st.latex(r"q_t=\ln\left(\frac{S_t\times \mathrm{CPI}^{\mathrm{US}}_t}{\mathrm{CPI}^{\mathrm{IR}}_t}\right)")
        st.markdown("کاهش $q$ نسبت به روند یعنی **تقویت حقیقی ریال** (مقدار مثبت در نمودار) که اثر انقباضی بر تقاضا و تورم دارد؛ بنابراین جزء شاخص برابر $-(q_t-\\text{روند})$ است. "
                    "داده‌های نرخ ارز بازار آزاد، نیما و مرکز مبادله از شبکهٔ اطلاع‌رسانی طلا و ارز جمع‌آوری شده است.")

    # ---------- ۳) رشد حقیقی نقدینگی ----------
    st.markdown("#### ۳) رشد حقیقی نقدینگی")
    f = go.Figure()
    f.add_trace(sline(X, D.m2_growth, "رشد اسمی نقدینگی", DORANGE))
    f.add_trace(sline(X, D.real_m2_growth, "رشد حقیقی نقدینگی", DGREEN))
    f.add_trace(sline(X, D.real_m2_growth - D.m2_gap, "روند", GREY, 1.6, dash="dot"))
    show(f, 1, h=420, ytitle="درصد", labels=X)
    with box("box_m2", "رشد حقیقی نقدینگی"):
        st.markdown("رشد حقیقی نقدینگی از تفاضل رشد نقدینگی و تورم نقطه‌به‌نقطه ($\\pi^{p}$) محاسبه می‌شود:")
        st.latex(r"g^{\mathrm{M2},\,\mathrm{real}}_t=\ln\left(\frac{\mathrm{M2}_t}{\mathrm{M2}_{t-12}}\right)-\ln\left(1+\pi^{p}_t\right)")
        st.markdown("رشد حقیقی بالاتر از روند به معنای شرایط **انبساطی** است؛ بنابراین جزء شاخص برابر منفی انحراف رشد حقیقی از روند است. "
                    "داده‌های نقدینگی ($\mathrm{M2}$) به‌صورت ماهانه از گزارش «گزیدهٔ آمارهای پولی و بانکی» منتشرشده توسط بانک مرکزی جمهوری اسلامی ایران استخراج شده‌اند.")

    # ---------- ۴) سهم اجزا ----------
    st.markdown("#### ۴) سهم اجزا در شاخص (وزن × z)")
    f = go.Figure()
    for c in cols:
        f.add_trace(go.Bar(x=X, y=Z[c] * weights[c], name=COMP_NAMES[c], marker_color=COLORS[c], marker_line_width=0))
    f.add_trace(sline(X, D.MCI, "MCI", BLACK, 2.4))
    f.update_layout(barmode="relative")
    show(f, 2, h=440, ytitle="انحراف معیار", labels=X)
    with box("box_mci", "شاخص شرایط پولی"):
        st.markdown("شاخص شرایط پولی (MCI) یک شاخص وزنی از سه معیار نرخ بهرهٔ حقیقی، نرخ ارز حقیقی و رشد حقیقی نقدینگی است. "
                    "اگر معیار استانداردشدهٔ نرخ بهرهٔ حقیقی $z^{r}_t$ با وزن $\\omega_r$، نرخ ارز حقیقی $z^{q}_t$ با وزن $\\omega_q$ و رشد حقیقی نقدینگی $z^{\mathrm{m2}}_t$ با وزن $\\omega_m$ باشد، "
                    "آنگاه شاخص شرایط پولی از رابطهٔ زیر محاسبه می‌شود:")
        st.latex(r"\mathrm{MCI}_t=\omega_r\,z^{r}_t+\omega_q\,z^{q}_t+\omega_m\,z^{\mathrm{m2}}_t")
        st.markdown("مقدار مثبت شاخص بیانگر سیاست پولی **انقباضی** و مقدار منفی آن بیانگر سیاست پولی **انبساطی** است.")

# ======================= تب ۳: نرخ‌های بهره و منحنی بازده تا سررسید =======================
SEASONS = {1: "بهار", 2: "تابستان", 3: "پاییز", 4: "زمستان"}

@st.cache_data(show_spinner=False)
def period_keys(Y, freq):
    """کلید دوره برای هر روز معامله؛ برچسب فارسی و تاریخ پایان دوره."""
    d = pd.DataFrame({"date": pd.Series(Y.date.unique())}).sort_values("date")
    jy = d.date.map(lambda x: jdatetime.date.fromgregorian(date=x.date()))
    if freq == "w":
        end = d.date + pd.to_timedelta((4 - d.date.dt.weekday) % 7, unit="D")   # جمعهٔ پایان هفته
        d["key"] = end.dt.strftime("%Y-%m-%d"); d["end"] = end
        d["label"] = ["هفتهٔ منتهی به " + jl(e, day=True) for e in end]
    elif freq == "m":
        d["key"] = [f"{j.year}-{j.month:02d}" for j in jy]
        d["label"] = [f"{jdatetime.date(j.year, j.month, 1).j_months_fa[j.month-1]} {fa(j.year)}" for j in jy]
        d["end"] = d.groupby("key").date.transform("max")
    elif freq == "q":
        d["key"] = [f"{j.year}-Q{(j.month-1)//3+1}" for j in jy]
        d["label"] = [f"{SEASONS[(j.month-1)//3+1]} {fa(j.year)}" for j in jy]
        d["end"] = d.groupby("key").date.transform("max")
    else:
        d["key"] = [f"{j.year}" for j in jy]
        d["label"] = [f"سال {fa(j.year)}" for j in jy]
        d["end"] = d.groupby("key").date.transform("max")
    return d

def curve_points(Y, dates, ref_end, types, known):
    sub = Y[Y.date.isin(dates) & Y.type.isin(types)]
    if known: sub = sub[(sub.type == "akhza") | (sub.coupon_source == "implied_rahavard")]
    if not len(sub): return sub
    rows = []
    for (sym, t), g in sub.groupby(["symbol", "type"]):
        w = g.value.clip(lower=1)
        mat = g.maturity.iloc[0]
        yrs = (mat - ref_end).days / 365.0
        rows.append({"symbol": sym, "type": t, "ytm": np.average(g.ytm, weights=w), "mat_years": yrs, "value": g.value.sum(), "n": len(g)})
    out = pd.DataFrame(rows)
    return out[out.mat_years > 0.03]

with tabs[2]:
    # ---------- ۱) مقایسه معیارهای نرخ بهره ----------
    st.markdown("#### ۱) مقایسه معیارهای نرخ بهره")
    PX = P.jlabel.map(fa).tolist()
    f = go.Figure()
    arad_c = "arad_y1"   # همهٔ ارادها (برای پوشش کامل؛ کوپن ارادهای سررسیدشده از نزدیک‌ترین نماد)
    f.add_trace(sline(PX, P["akhza_y1"] * 100, "اخزای یکساله", BLUE))
    f.add_trace(sline(PX, P[arad_c] * 100, "اراد یکساله", RED))
    if "corridor_ceiling" in P:
        f.add_trace(sline(PX, P.corridor_ceiling, "سقف کریدور", BLACK, 2, dash="dash"))
        f.add_trace(sline(PX, P.corridor_floor, "کف کریدور", DGREEN, 2, dash="dash"))
    show(f, 1, h=440, ytitle="سالانه مؤثر (درصد)", labels=PX)
    st.caption("نرخ یکسالهٔ اخزا و اراد: درون‌یابی بازده تا سررسید در ۳۶۵ روز؛ در ماه‌هایی که ورقه‌ای در دو طرف ۳۶۵ روز معامله نشده، "
               "نرخ یکساله از منحنی نلسون، سیگل و سونسون برازش‌شده بر همهٔ معاملات همان ماه برآورد شده است. "
               "برای اراد، به دلیل پراکندگی زیاد بازده‌ها، نرخ یکساله از منحنی نلسون، سیگل و سونسون برازش‌شده بر همهٔ ارادهای معامله‌شدهٔ ماه در ۳۶۵ روز خوانده می‌شود "
               "و از همهٔ ارادها (صرف‌نظر از گزینهٔ کوپن معلوم) محاسبه شده تا پوشش زمانی کامل باشد. بازده‌های پرت روزانه (مثلاً اخزا۱۰۵) حذف شده‌اند. "
               "سقف و کف کریدور از اطلاعیه‌ها و صفحهٔ نرخ‌های سیاستی بانک مرکزی (از خرداد ۱۳۹۹).")

    # ---------- ۲) منحنی بازده تا سررسید ----------
    st.markdown("#### ۲) منحنی بازده تا سررسید اوراق (روش نلسون، سیگل و سونسون)")
    cA, cB = st.columns([1, 2.2])
    freq = cA.radio("دورهٔ زمانی منحنی", ["w", "m", "q", "y"], horizontal=True,
                    format_func=lambda x: {"w": "هفتگی", "m": "ماهانه", "q": "فصلی", "y": "سالانه"}[x], index=1)
    pk = period_keys(Y_all[["date"]].drop_duplicates(), freq)
    plist = pk.drop_duplicates("key")[["key", "label", "end"]].reset_index(drop=True)
    labmap = dict(zip(plist.key, plist.label))
    psel = cB.selectbox("انتخاب دوره (هر هفته، ماه، فصل یا سال دلخواه)", plist.key.tolist()[::-1], index=0, format_func=lambda k: labmap[k])
    rowp = plist[plist.key == psel].iloc[0]
    dates = pk[pk.key == psel].date
    cv = curve_points(Y_all, set(dates), pd.Timestamp(rowp.end), ["akhza", "arad"], known_only)
    f = go.Figure()
    for t, nm, colr in [("akhza", "اخزا", BLUE), ("arad", "اراد", RED)]:
        g = cv[cv.type == t].sort_values("mat_years") if len(cv) else cv
        if not len(g): continue
        f.add_trace(go.Scatter(x=g.mat_years, y=g.ytm * 100, mode="markers", name=nm,
                               marker=dict(color=colr, size=np.clip(np.log10(g.value.clip(lower=10)) * 1.6, 7, 18), line=dict(color="white", width=1)),
                               customdata=np.stack([g.symbol.map(fa), [fnum(v * 100, 2) for v in g.ytm], [fnum(v, 2) for v in g.mat_years]], axis=1),
                               hovertemplate="%{customdata[0]}<br>بازده تا سررسید: %{customdata[1]} درصد<br>زمان تا سررسید: %{customdata[2]} سال<extra></extra>"))
        if len(g) >= 4:
            p = fit_nss(g.mat_years.values, g.ytm.values, g.value.clip(lower=1).values ** 0.5)
            if p is not None:
                tt = np.linspace(max(0.02, g.mat_years.min() * 0.8), g.mat_years.max() * 1.03, 120)
                yy = nss(tt, *p) * 100
                f.add_trace(go.Scatter(x=tt, y=yy, mode="lines", name=f"منحنی {nm} (NSS)", line=dict(color=colr, width=2.6, dash="dash"),
                                       customdata=[fnum(v, 2) for v in yy], hovertemplate="%{customdata} درصد<extra></extra>"))
    if len(f.data):
        style(f, 470, ytitle="بازده تا سررسید (درصد)", xtitle="زمان تا سررسید (سال)", hover="closest")
        fa_axis(f, "x", rng=(0, max(1.0, float(cv.mat_years.max()) * 1.05)))
        st.plotly_chart(f, width="stretch")
        st.caption(f"{rowp.label}: {fa(len(cv))} ورقه ({fa((cv.type=='akhza').sum())} اخزا، {fa((cv.type=='arad').sum())} اراد). "
                   "بازده هر ورقه میانگین وزنی (بر حسب ارزش معاملات) بازده‌های روزانهٔ آن در دوره است و زمان تا سررسید از پایان دوره سنجیده شده است. "
                   "منحنی برای هر نوع اوراق فقط وقتی برازش می‌شود که دست‌کم ۴ ورقه معامله شده باشد.")
    else:
        st.info("در این دوره معامله‌ای از اوراق ثبت نشده است.")

    # ---------- ۳) سطح و شیب ----------
    st.markdown("#### ۳) سطح و شیب منحنی بازده تا سررسید")
    if "akhza_long" in P:
        f = go.Figure()
        f.add_trace(sline(PX, P.akhza_short * 100, "اخزا کوتاه‌مدت (۶ ماه یا کمتر)", DORANGE))
        f.add_trace(sline(PX, P.akhza_long * 100, "اخزا بلندمدت (۱/۵ سال یا بیشتر)", DGREEN))
        add_sbar(f, PX, (P.akhza_long - P.akhza_short) * 100, "اسپرد بلندمدت − کوتاه‌مدت", opacity=0.8)
        show(f, 1, h=420, ytitle="درصد", labels=PX)
    with box("box_slope", "سطح و شیب منحنی بازده"):
        st.markdown("**سطح منحنی** نشان می‌دهد پول در بازار بدهی چقدر گران است و دولت با چه نرخی قرض می‌گیرد؛ هرچه سطح منحنی نسبت به تورم بالاتر باشد، شرایط پولی سخت‌تر است. "
                    "**شیب منحنی** آینهٔ انتظارات بازار است: شیب مثبت و تند نشان می‌دهد بازار انتظار دارد نرخ‌ها یا تورم در آینده بالا برود، "
                    "یا برای نگه‌داشتن اوراق بلندمدت صرف ریسک بیشتری طلب می‌کند. شیب منفی یا **منحنی معکوس** نشان می‌دهد نرخ‌های کوتاه‌مدت بالا رفته‌اند؛ "
                    "وضعیتی که معمولاً نشانهٔ کمبود نقدینگی در کوتاه‌مدت یا انقباض فعلی است، همراه با این انتظار که نرخ‌ها بعداً پایین بیایند.")

# ======================= تب ۴: وزن‌ها و مدل =======================
with tabs[3]:
    with box("boxw_method", "روش وزن‌دهی شاخص شرایط پولی"):
        st.markdown("در داشبورد دو روش برای وزن‌دهی شاخص شرایط پولی وجود دارد و در هر دو روش، وزن‌ها طوری نرمال می‌شوند که جمع قدرمطلق آن‌ها برابر یک شود. "
                    "روش اول، **وزن‌دهی دستی** است که در آن می‌توان وزن‌ها را به‌دلخواه تنظیم کرد. روش دوم، **وزن‌دهی مبتنی بر تخمین اقتصادسنجی** است. "
                    "ایدهٔ استاندارد شاخص شرایط پولی آن است که وزن هر جزء متناسب با اثر آن بر هدف نهایی سیاست پولی، یعنی تورم یا تولید، باشد. برای این منظور سه مدل در نظر گرفته شده است.")
        st.markdown("##### الف) کالیبره کردن با تورم آتی (OLS)")
        st.markdown("تغییر تورم در $h$ ماه آینده ($h\\in\\{6,9,12\\}$) روی وقفه‌های اجزای شاخص رگرس می‌شود و خطای استاندارد با روش HAC اصلاح می‌گردد:")
        st.latex(r"\pi_{t+h}-\pi_t=c+\sum_{i}\sum_{l=0}^{L-1}\beta_{i,l}\,z_{i,t-l}+\varepsilon_t")
        st.markdown("اثر هر جزء برابر با جمع ضرایب وقفه‌های آن است:")
        st.latex(r"\beta_i=\sum_{l=0}^{L-1}\beta_{i,l}")
        st.markdown("##### ب) خودرگرسیون برداری (VAR) و تابع واکنش")
        st.markdown("در این روش یک مدل خودرگرسیون برداری شامل سه جزء شاخص شرایط پولی و تغییر تورم تخمین زده می‌شود و تعداد وقفه با معیار AIC انتخاب می‌گردد. "
                    "سپس اثر تجمعی یک تکانه به هر جزء بر تورم تا افق $h$ ماه، با تجزیهٔ چولسکی، محاسبه و به‌عنوان $\\beta_i$ در نظر گرفته می‌شود. "
                    "مزیت این روش آن است که اثرات متقابل اجزا بر یکدیگر را نیز لحاظ می‌کند.")
        st.markdown("##### ج) معادلهٔ IS")
        st.markdown("در این روش، که همان روش کلاسیک شاخص شرایط پولی بانک مرکزی کاناداست، شاخص بر اساس منحنی تعادل بازار محصول (IS) محاسبه می‌شود. "
                    "رشد فصلی تولید ناخالص داخلی بدون نفت روی وقفه‌های فصلی اجزای شاخص و یک وقفه از رشد تولید رگرس می‌شود:")
        st.latex(r"g^{Y}_t=c+\rho\,g^{Y}_{t-1}+\sum_{i}\sum_{l=1}^{L}\beta_{i,l}\,\bar{z}_{i,t-l}+\varepsilon_t")
        st.markdown("در این حالت، وزن‌ها اثر هر جزء بر تقاضای کل را نشان می‌دهند.")
        st.markdown("##### تبدیل ضرایب به وزن")
        st.markdown("اجزای شاخص طوری تعریف شده‌اند که مقدار مثبت به معنای شرایط انقباض پولی است؛ بنابراین بر اساس نظریه، اثر آن‌ها بر تورم یا تولید منفی است "
                    "و وزن هر جزء متناسب با $-\\beta_i$ در نظر گرفته می‌شود. سه گزینه برای قید علامت وجود دارد:")
        st.markdown("- **اندازهٔ اثر (پیش‌فرض):** $w_i\\propto|\\beta_i|$؛ تنها بزرگی اثر اهمیت دارد و علامت نظری تحمیل می‌شود. این گزینه از آن رو پیش‌فرض است که در داده‌های ایران معمولاً «معمای قیمت» مشاهده می‌شود، یعنی نرخ بهرهٔ بالاتر با تورم بالاتر همراه بوده است.\n"
                    "- **حذف اجزای خلاف نظریه:** جزئی که علامت ضریب آن خلاف نظریه باشد وزن صفر می‌گیرد: $w_i\\propto\\max(-\\beta_i,0)$.\n"
                    "- **بدون قید:** $w_i\\propto-\\beta_i$؛ در این حالت وزن ممکن است منفی شود.")
        st.markdown("در همهٔ حالت‌ها وزن‌ها چنین نرمال می‌شوند:")
        st.latex(r"w_i=\frac{\hat{w}_i}{\sum_j\left|\hat{w}_j\right|}")
        st.markdown("##### گزینه‌های تکمیلی")
        st.markdown("**وزن‌های متغیر در زمان.** وزن‌ها را می‌توان با پنجرهٔ غلتان ۶۰ماهه یا با رگرسیون ضرایب متغیر در زمان (TVP) و فیلتر کالمن تخمین زد. "
                    "در حالت دوم، ضرایب از فرایند گام تصادفی پیروی می‌کنند:")
        st.latex(r"\begin{aligned}\pi_t-\pi_{t-h}&=c_t+\sum_i\beta_{i,t}\,z_{i,t-h}+\varepsilon_t\\ \beta_t&=\beta_{t-1}+\eta_t\end{aligned}")
        st.markdown("این گزینه نشان می‌دهد اهمیت هر کانال، برای مثال نرخ ارز، در طول زمان چگونه تغییر کرده است.")
        st.markdown("**نوار عدم قطعیت.** با بوت‌استرپ بلوکی (۲۰۰ تکرار با بلوک‌های ۱۲ماهه)، وزن‌ها بارها دوباره تخمین زده می‌شوند و صدک‌های ۵ و ۹۵ شاخص به‌صورت نوار نمایش داده می‌شوند. "
                    "اگر این نوار صفر را قطع کند، حکم انبساطی یا انقباضی بودن سیاست پولی قطعی نیست.")

    st.markdown("#### ۱) وزن‌های فعلی")
    c1, c2 = st.columns([1, 1.3])
    with c1:
        f = go.Figure(go.Pie(labels=[COMP_NAMES[c] for c in cols], values=[abs(weights[c]) for c in cols], marker_colors=[COLORS[c] for c in cols],
                             hole=0.5, text=[fnum(abs(weights[c]) / (sum(abs(weights[k]) for k in cols) or 1) * 100, 0, pct=True) for c in cols], textinfo="text",
                             hovertemplate="%{label}<extra></extra>", sort=False))
        style(f, 340, yaxes=(), hover="closest")
        st.plotly_chart(f, width="stretch")
    with c2:
        tb = pd.DataFrame({"جزء": [COMP_NAMES[c] for c in cols], "وزن": [weights[c] for c in cols]})
        if est is not None and "weights" in est:
            tb["β تجمعی"] = [est["beta"][c] for c in cols]
            tb["علامت مطابق نظریه (β<0)"] = ["بله" if est["beta"][c] < 0 else "خیر" for c in cols]
        st.dataframe(fa_df(tb, default_nd=3), hide_index=True, width="stretch")
        if est is not None and "weights" in est:
            st.markdown(f"<div class='card'>{fa(est['desc'])}<br>تعداد مشاهده: {fa(est['nobs'])}" + (f" · R² = {fnum(est['r2'], 2)}" if est.get("r2") is not None else "") + "</div>", unsafe_allow_html=True)
            if any(est["beta"][c] >= 0 for c in cols):
                st.warning("برای برخی اجزا علامت تخمینی خلاف انتظار نظری است (مثلاً «معمای قیمت»). در حالت پیش‌فرض فقط اندازهٔ اثر |β| برای وزن به کار می‌رود.")
            if est_method != "var":
                with st.expander("خروجی کامل رگرسیون"):
                    st.text(est["model"].summary().as_text())
        else:
            st.info("وزن‌دهی دستی فعال است. برای دیدن تخمین اقتصادسنجی، در نوار کناری «تخمینی» را انتخاب کنید.")
            pre = estimate_ols_infl(Pm, Z, cols, 12, 3, "abs")
            if pre: st.markdown("برای مقایسه، وزن‌های کالیبره با تورم ۱۲ ماه آینده: " + "؛ ".join(f"{COMP_NAMES[c]}: {fnum(pre['weights'][c], 2)}" for c in cols))
    if est is not None and est_method == "var" and "irf" in est:
        st.markdown("#### واکنش تجمعی تورم به تکانهٔ هر جزء")
        irf = est["irf"]; k = est["columns"].index("pi")
        f = go.Figure(); hx = list(range(irf.orth_cum_effects.shape[0]))
        for c in cols:
            j = est["columns"].index(c)
            f.add_trace(sline(hx, irf.orth_cum_effects[:, k, j], COMP_NAMES[c], COLORS[c]))
        show(f, 3, h=340, ytitle="واحد درصد", xtitle="ماه پس از تکانه", xnum=True)
    st.markdown("#### ۲) وزن‌های متغیر در زمان")
    tv_m = st.radio("روش", ["kalman", "rolling"], horizontal=True, format_func=lambda x: "TVP با فیلتر کالمن" if x == "kalman" else "پنجرهٔ غلتان ۶۰ماهه")
    tvw = kalman_tvp_weights(Pm, Z, cols, h=12, nonneg="abs")[0] if tv_m == "kalman" else rolling_weights(Pm, Z, cols, h=12, window=60, nonneg="abs")
    f = go.Figure()
    for c in cols:
        f.add_trace(sline(X, tvw[c], COMP_NAMES[c], COLORS[c]))
    show(f, 2, h=380, ytitle="وزن", labels=X)
    st.caption("هر دو روش «بلادرنگ»اند: وزن ماه t فقط با اطلاعات تا همان ماه تخمین زده می‌شود.")
    if bands is not None:
        st.markdown("#### ۳) توزیع بوت‌استرپ وزن‌ها")
        f = go.Figure()
        for c in cols:
            if c in bw: f.add_trace(go.Box(y=bw[c], name=COMP_NAMES[c], marker_color=COLORS[c], hoverinfo="skip"))
        style(f, 340, ytitle="وزن", hover=False)
        st.plotly_chart(f, width="stretch")

# ======================= تب ۵: داده‌ها و منابع =======================
with tabs[4]:
    st.markdown("#### ۱) وضعیت منابع داده")
    stt = pd.DataFrame([{"منبع": k, "وضعیت": "✅" if v["ok"] else "❌", "توضیح": v["info"], "به‌روزرسانی": v["updated"]} for k, v in STATUS.items()])
    st.dataframe(fa_df(stt), hide_index=True, width="stretch")

    st.markdown("#### ۲) جدول تورم (شاخص یکپارچهٔ بانک مرکزی، پایهٔ ۱۴۰۰ = ۱۰۰)")
    with box("boxsrc_cpi", "روش ساخت سری تورم"):
        st.markdown("داده‌های تورم از گزارش‌های ماهانهٔ بانک مرکزی استخراج و به روش زنجیره‌ای به پایهٔ ۱۴۰۰ پیوند داده شده‌اند. "
                    "همهٔ گزارش‌های ماهانهٔ شاخص بهای کالاها و خدمات مصرفی (صفحهٔ cbi.ir/simplelist/1611) برای همهٔ سال‌ها و پایه‌های ۱۳۷۶، ۱۳۸۳، ۱۳۹۰، ۱۳۹۵ و ۱۴۰۰ گردآوری شد. "
                    "برای هر ماه عدد شاخص، سال پایه و نرخ‌های تورم ماهانه، نقطه‌به‌نقطه و دوازده‌ماهه ذخیره و فایل‌های خام نگه داشته شده‌اند. "
                    "پایهٔ ۱۴۰۰ مرجع است؛ برای ماه‌های قبل، رشد ماهانهٔ شاخص از سری پایهٔ قدیم به عقب روی شاخص پایهٔ ۱۴۰۰ اعمال می‌شود و نقطهٔ اتصال، ماهی است که در هر دو پایه شاخص دارد:")
        st.latex(r"I^{1400}_t=I^{1400}_{L}\times\frac{I^{\mathrm{old}}_t}{I^{\mathrm{old}}_{L}}\qquad(t<L)")
        st.markdown("نرخ‌های تورم سپس از شاخص یکپارچه دوباره محاسبه و با ارقام منتشرشدهٔ بانک مرکزی مقایسه شده‌اند. ماهی که در گزارش‌ها پیدا نشود خالی می‌ماند و در جدول با «ناموجود» مشخص می‌شود.")
    lk = LINKS.copy()
    lk_show = pd.DataFrame({"ماه پیوند": [f"{a}/{b:02d}" for a, b in zip(lk.link_jyear, lk.link_jmonth)], "پایهٔ قدیم": lk.old_base.astype(str),
                            "پایهٔ جدید": lk.new_base.astype(str), "شاخص در پایهٔ قدیم": lk.index_old_base, "شاخص در سری پیوندی (۱۴۰۰=۱۰۰)": lk.index_new_series,
                            "ضریب تبدیل": lk.factor})
    st.markdown("**ماه‌های پیوند**")
    st.dataframe(fa_df(lk_show, nd={"ضریب تبدیل": 5, "شاخص در سری پیوندی (۱۴۰۰=۱۰۰)": 3, "شاخص در پایهٔ قدیم": 1}), hide_index=True, width="stretch")
    C = CPI.copy()
    C["same"] = C.report_base_year == C.src_base
    cov = C.groupby("src_base").jlabel.agg(["count", "min", "max"]).reset_index()
    cov.columns = ["پایهٔ منبع", "تعداد ماه", "از", "تا"]; cov["پایهٔ منبع"] = cov["پایهٔ منبع"].astype(int).astype(str)
    cc = st.columns([1, 1.3])
    with cc[0]:
        st.markdown("**پوشش هر پایه در سری یکپارچه**")
        st.dataframe(fa_df(cov), hide_index=True, width="stretch")
    with cc[1]:
        st.markdown("**مقایسهٔ نرخ‌های بازمحاسبه‌شده با ارقام منتشرشده (حداکثر قدرمطلق اختلاف، واحد درصد)**")
        rows = []
        for lab, sub in [("گزارش هم‌پایه با سری", C[C.same]), ("گزارش با پایهٔ متفاوت (قبل از پیوند)", C[~C.same & C.report_base_year.notna()])]:
            rows.append({"مقایسه": lab, "تعداد ماه": len(sub), "ماهانه": sub.diff_mom.abs().max(), "نقطه‌به‌نقطه": sub.diff_p2p.abs().max(), "دوازده‌ماهه": sub.diff_12m.abs().max()})
        st.dataframe(fa_df(pd.DataFrame(rows)), hide_index=True, width="stretch")
        nmiss = int(C.missing.astype(bool).sum())
        st.caption(("ماه ناموجود: " + "، ".join(fa(x) for x in C.loc[C.missing.astype(bool), "jlabel"])) if nmiss else
                   f"همهٔ ماه‌های {fa(C.jlabel.iloc[0])} تا {fa(C.jlabel.iloc[-1])} در گزارش‌های بانک مرکزی پیدا شد (ماه ناموجود: ۰).")
    T = C.iloc[::-1]
    tab = pd.DataFrame({"ماه": T.jlabel, "شاخص (۱۴۰۰=۱۰۰)": T.cpi_index, "پایهٔ منبع": T.src_base.map(lambda v: "" if pd.isna(v) else str(int(v))),
                        "ماه پیوند": T.link_month.astype(bool).map({True: "پیوند", False: ""}),
                        "ماهانه": T.cpi_mom, "نقطه‌به‌نقطه": T.cpi_p2p, "دوازده‌ماهه": T.cpi_12m,
                        "ماهانه (منتشرشده)": T.pub_mom, "نقطه‌به‌نقطه (منتشرشده)": T.pub_p2p, "دوازده‌ماهه (منتشرشده)": T.pub_infl_12m,
                        "پایهٔ گزارش": T.report_base_year.map(lambda v: "" if pd.isna(v) else str(int(v))),
                        "وضعیت": T.missing.astype(bool).map({True: "ناموجود", False: ""})})
    st.dataframe(fa_df(tab, nd={"شاخص (۱۴۰۰=۱۰۰)": 3, "ماهانه": 2, "نقطه‌به‌نقطه": 2, "دوازده‌ماهه": 2,
                               "ماهانه (منتشرشده)": 1, "نقطه‌به‌نقطه (منتشرشده)": 1, "دوازده‌ماهه (منتشرشده)": 1}),
                 hide_index=True, width="stretch", height=420)
    st.caption("نرخ‌ها به درصد. ستون «ماه پیوند» ماه‌هایی را نشان می‌دهد که سری پایهٔ قدیم در آن به سری پایهٔ جدید متصل شده است. "
               "در ماه‌هایی که گزارش منتشرشده هنوز با پایهٔ قدیم بوده، اختلاف نرخ بازمحاسبه‌شده با رقم منتشرشده ناشی از تغییر سبد و وزن‌های پایه است.")

    st.markdown("#### ۳) کنترل کیفیت نقدینگی (M2)")
    if MONVAL is not None:
        fl = [c for c in MONVAL.columns if c.startswith("flag_")] + ["missing"]
        bad = MONVAL[MONVAL[fl].astype(bool).any(axis=1)]
        names = {"flag_zero_growth": "رشد صفر", "flag_dup_lastyear": "تکرار رقم سال قبل", "flag_mom_outlier": "جهش ماهانهٔ غیرعادی", "flag_yoy_mismatch": "ناسازگاری رشد سالانه با فایل", "missing": "ناموجود"}
        st.markdown(f"نقدینگی ماهانه از {fa(int(MONVAL.jyear.min()))}/{fa('%02d' % int(MONVAL.jmonth.iloc[0]))} تا {fa(int(MONVAL.jyear.max()))}/{fa('%02d' % int(MONVAL.jmonth.iloc[-1]))} "
                    f"از فایل‌های «گزیدهٔ آمارهای پولی و بانکی» دوباره استخراج شد. در هر فایل، ستون مانده‌ها بر اساس جهت جدول (قدیم به جدید یا برعکس) و سازگاری با درصد تغییر اعلامی همان فایل انتخاب می‌شود "
                    f"(خطای نسخهٔ قبل که در فایل‌های اسفند رقم اسفند سال قبل را برمی‌داشت و رشد اسمی ۱۳۹۹/۱۲ را صفر نشان می‌داد اصلاح شد). ماه‌های دارای هشدار: {fa(len(bad))}.")
        if len(bad):
            bshow = pd.DataFrame({"ماه": [f"{a}/{int(b):02d}" for a, b in zip(bad.jyear, bad.jmonth)], "نقدینگی (هزار میلیارد ریال)": bad.m2,
                                  "رشد سالانه (سری)": bad.yoy_series, "رشد سالانه (فایل)": bad.yoy_file,
                                  "هشدار": ["، ".join(names[c] for c in fl if r[c]) for _, r in bad.iterrows()]})
            st.dataframe(fa_df(bshow, nd={"نقدینگی (هزار میلیارد ریال)": 1}), hide_index=True, width="stretch")

    st.markdown("#### ۴) سری‌های ناموجود یا ناقص")
    def gap_line(k, lab):
        if k in GAPS: return f"- **{lab}:** پس از پر کردن خلأها، {fa(GAPS[k][1])} ماه خالی در کل بازهٔ پانل (شامل ماه‌های پیش از انتشار این اوراق)."
        return ""
    st.markdown(f"""
- **مرکز مبادلهٔ ارز و طلا (ice.ir):** پاسخ 403. نرخ «نیما/فروش» شبکهٔ اطلاع‌رسانی طلا و ارز (که اکنون در مرکز مبادله منتشر می‌شود) به‌عنوان نرخ رسمی/مرکز مبادله استفاده شده است.
- **نرخ یکسالهٔ اخزا:** در ۱۳۹۴/۰۹، ۱۳۹۴/۱۰ و ۱۳۹۶/۰۵ تا ۱۳۹۶/۰۷ فقط یک یا چند اخزای کوتاه‌مدت (حداکثر حدود سه ماه تا سررسید) معامله شده است و نرخ یکساله قابل برآورد نیست؛ این ماه‌ها خالی مانده‌اند.
- **نرخ یکسالهٔ اراد:** در ۱۳۹۸/۱۲ تا ۱۳۹۹/۰۳ همهٔ ارادهای معامله‌شده بیش از سه سال تا سررسید داشتند؛ این ماه‌ها خالی مانده‌اند.
- **اخزای بلندمدت (۱/۵ سال یا بیشتر):** تا ۱۳۹۶/۰۷ اخزای بلندمدت در بازار نبود.
- **نرخ کوپن اراد:** منتشر نمی‌شود؛ برای ارادهای فعال از بازده تا سررسید پایگاه ره‌آورد ۳۶۵ استخراج شد و برای ارادهای سررسیدشده فرضی است (قابل حذف با گزینهٔ نوار کناری).
- **نقدینگی ۱۴۰۵:** بانک مرکزی تا زمان جمع‌آوری فقط تا اسفند ۱۴۰۴ منتشر کرده است.
- **نرخ بازار بین بانکی:** از ۱۳۹۹/۱۱/۲۵ (صفحهٔ نرخ‌های سیاستی بانک مرکزی، همهٔ سال‌ها)؛ سقف و کف کریدور از ۱۳۹۹/۰۳/۱۰.
""")
    st.markdown("#### ۵) پانل داده ماهانه")
    show_cols = ["jlabel", "cpi_index", "cpi_mom", "cpi_p2p", "cpi_12m", "akhza_y1", "arad_y1", "interbank", "corridor_ceiling", "corridor_floor",
                 "usd_free", "usd_nima", "m2", "base", "credit"]
    shw = Pm[[c for c in show_cols if c in Pm]].iloc[::-1].copy()
    for c in ["akhza_y1", "arad_y1"]:
        if c in shw: shw[c] = shw[c] * 100
    shw = shw.rename(columns={"jlabel": "ماه", "cpi_index": "شاخص قیمت (۱۴۰۰=۱۰۰)", "cpi_mom": "تورم ماهانه", "cpi_p2p": "تورم نقطه‌به‌نقطه",
                              "cpi_12m": "تورم دوازده‌ماهه", "akhza_y1": "اخزای یکساله", "arad_y1": "اراد یکساله", "interbank": "نرخ بین بانکی",
                              "corridor_ceiling": "سقف کریدور", "corridor_floor": "کف کریدور", "usd_free": "دلار آزاد (ریال)",
                              "usd_nima": "دلار نیما/مرکز مبادله (ریال)", "m2": "نقدینگی (هزار میلیارد ریال)", "base": "پایه پولی", "credit": "بدهی بخش غیردولتی"})
    st.dataframe(fa_df(shw), width="stretch", height=360, hide_index=True)
    st.caption("نرخ‌ها به درصد؛ نقدینگی، پایهٔ پولی و بدهی بخش غیردولتی به هزار میلیارد ریال.")
    st.download_button("⬇️ دانلود پانل ماهانه (CSV)", Pm.to_csv(index=False).encode("utf-8-sig"), "panel_monthly.csv")
    st.download_button("⬇️ دانلود سری تورم یکپارچه (CSV)", CPI.to_csv(index=False).encode("utf-8-sig"), "cbi_cpi_monthly.csv")
    st.download_button("⬇️ دانلود شاخص و اجزا (CSV)", D.drop(columns=["X"]).assign(**{f"z_{c}": Z[c] for c in cols}).to_csv(index=False).encode("utf-8-sig"), "mci_components.csv")
    st.caption("همهٔ داده‌ها در پوشهٔ data/ (تمیز: data/clean، پایگاه SQLite: data/iran_mci.sqlite) ذخیره شده‌اند. "
               "برای به‌روزرسانی: python update_data.py")
