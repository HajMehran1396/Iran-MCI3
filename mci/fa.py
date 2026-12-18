"""ابزارهای نمایش فارسی: ارقام فارسی، ممیز «/»، تاریخ شمسی و سبک یکسان نمودارهای Plotly."""
import math, re
import numpy as np, pandas as pd, jdatetime

FA = str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹")
FONT = "XB Niloofar"

# رنگ‌ها (طبق درخواست کاربر)
BLUE = "#1f77b4"      # آبی کلاسیک
RED = "#d62728"       # قرمز کلاسیک
DGREEN = "#006400"    # سبز پررنگ
DORANGE = "#ff8c00"   # نارنجی پررنگ
BLACK = "#000000"
GREY = "#555555"
NAVY = "#0d47a1"

def fa(s):
    """همه ارقام لاتین را فارسی و ممیز اعشاری (نقطه بین دو رقم) را «/» می‌کند."""
    if s is None: return ""
    s = str(s)
    s = re.sub(r"(?<=\d)\.(?=\d)", "/", s)
    return s.translate(FA)

def fnum(x, nd=1, sign=False, pct=False, thousands=True, na="—", iso=True):
    try:
        if x is None or (isinstance(x, float) and not np.isfinite(x)) or pd.isna(x): return na
    except (TypeError, ValueError):
        return fa(x)
    x = float(x)
    f = f"{{:{'+' if sign else ''}{',' if thousands else ''}.{nd}f}}".format(x)
    f = f.replace(",", "٬").replace(".", "/")
    if f.startswith("-"): f = "−" + f[1:]
    f = f.translate(FA) + ("٪" if pct else "")
    # علامت منفی/مثبت در متن راست‌به‌چپ: جداسازی جهت (LRI…PDI) تا علامت سمت چپ عدد بماند
    return "\u2066" + f + "\u2069" if (iso and f[:1] in "−+") else f

def jl(ts, day=False):
    if ts is None or pd.isna(ts): return ""
    d = jdatetime.date.fromgregorian(date=pd.Timestamp(ts).date())
    return fa(f"{d.year}/{d.month:02d}" + (f"/{d.day:02d}" if day else ""))

def jlab(label):
    """«1404/05» → «۱۴۰۴/۰۵»"""
    return fa(label)

def _cell(f):
    """جدول‌های استریملیت (glide) سلول‌های دارای ارقام فارسی را راست‌به‌چپ رسم می‌کنند؛ برای این‌که علامت منفی
    سمت چپ عدد دیده شود، علامت در ترتیب منطقی بعد از عدد قرار می‌گیرد."""
    if f[:1] in "−+": return f[1:] + f[0]
    return f

def fa_df(df, nd=None, default_nd=2):
    """نسخه نمایشی جدول: اعداد با ارقام فارسی و ممیز «/»؛ متن‌ها با ارقام فارسی."""
    nd = nd or {}
    out = pd.DataFrame(index=df.index)
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_bool_dtype(s):
            out[c] = s.map(lambda v: "بله" if v else "")
        elif pd.api.types.is_integer_dtype(s):
            out[c] = s.map(lambda v: _cell(fnum(v, 0, thousands=False, iso=False)))
        elif pd.api.types.is_float_dtype(s):
            k = nd.get(c, default_nd)
            out[c] = s.map(lambda v, k=k: _cell(fnum(v, k, iso=False)))
        elif pd.api.types.is_datetime64_any_dtype(s):
            out[c] = s.map(lambda v: jl(v, day=True))
        else:
            out[c] = s.map(lambda v: "" if v is None or (isinstance(v, float) and np.isnan(v)) else fa(v))
    out.columns = [fa(c) for c in df.columns]
    return out

# ---------------------------------------------------------------- نمودارها
def nice_ticks(lo, hi, n=6):
    if not (np.isfinite(lo) and np.isfinite(hi)): return []
    if hi == lo: hi = lo + 1
    raw = (hi - lo) / max(n, 1)
    mag = 10 ** math.floor(math.log10(raw))
    step = min([m * mag for m in (1, 2, 2.5, 5, 10)], key=lambda s: abs(s - raw))
    a = math.floor(lo / step) * step; b = math.ceil(hi / step) * step
    ticks = np.arange(a, b + step / 2, step)
    return [round(t, 10) for t in ticks]

def _nd_for(ticks):
    if len(ticks) < 2: return 0
    st = abs(ticks[1] - ticks[0])
    return 0 if st >= 1 else (1 if st >= 0.1 else 2)

def _axis_values(fig, axis):
    vals = []
    for tr in fig.data:
        ya = getattr(tr, "yaxis", None) or "y"
        xa = getattr(tr, "xaxis", None) or "x"
        if axis.startswith("y") and ya != axis: continue
        if axis.startswith("x") and xa != axis: continue
        v = tr.y if axis.startswith("y") else tr.x
        if v is None: continue
        try:
            arr = pd.to_numeric(pd.Series(list(v)), errors="coerce").to_numpy(dtype=float)
        except Exception:
            continue
        if getattr(tr, "type", "") == "bar" and getattr(fig.layout, "barmode", None) == "relative" and axis.startswith("y"):
            continue
        vals.append(arr[np.isfinite(arr)])
    # میله‌های انباشته: جمع مثبت‌ها و منفی‌ها
    if axis.startswith("y") and getattr(fig.layout, "barmode", None) == "relative":
        bars = [tr for tr in fig.data if getattr(tr, "type", "") == "bar" and (getattr(tr, "yaxis", None) or "y") == axis]
        if bars:
            M = pd.DataFrame({i: pd.to_numeric(pd.Series(list(b.y)), errors="coerce") for i, b in enumerate(bars)})
            vals.append(M.clip(lower=0).sum(axis=1).to_numpy()); vals.append(M.clip(upper=0).sum(axis=1).to_numpy())
    vals = [v for v in vals if len(v)]
    return np.concatenate(vals) if vals else np.array([])

def fa_axis(fig, axis="y", n=6, rng=None, nd=None):
    """برچسب‌های محور عددی با ارقام فارسی (tickvals/ticktext صریح)."""
    if rng is None:
        v = _axis_values(fig, axis)
        if not len(v): return
        lo, hi = float(np.nanmin(v)), float(np.nanmax(v))
        pad = (hi - lo) * 0.04 or 1
        lo, hi = lo - pad, hi + pad
    else:
        lo, hi = rng
    t = nice_ticks(lo, hi, n)
    k = _nd_for(t) if nd is None else nd
    name = axis[0] + "axis" + axis[1:]
    fig.layout[name].update(tickmode="array", tickvals=t, ticktext=[fnum(x, k) for x in t],
                            range=list(rng) if rng is not None else [lo, hi])

def legend_top(fig, y=1.02):
    fig.update_layout(legend=dict(orientation="h", x=0.5, xanchor="center", y=y, yanchor="bottom",
                                  font=dict(family=FONT, size=15), bgcolor="rgba(255,255,255,0)"))

def style(fig, h=420, ytitle=None, y2title=None, xtitle=None, hover="x unified", legend=True, yaxes=("y",), nd=None, yrange=None):
    """سبک واحد همه نمودارها: بدون عنوان، راهنما بالای نمودار و وسط‌چین، قلم XB Niloofar، ارقام فارسی، ممیز «/»."""
    fig.update_layout(title=None, height=h, template="plotly_white", hovermode=hover,
                      separators="/٬", font=dict(family=FONT, size=15, color="#222"),
                      hoverlabel=dict(font=dict(family=FONT, size=15)),
                      margin=dict(l=10, r=10, t=60 if legend else 20, b=10), showlegend=legend)
    if legend: legend_top(fig)
    if ytitle: fig.layout.yaxis.title = dict(text=ytitle, font=dict(family=FONT, size=16))
    if y2title: fig.layout.yaxis2.title = dict(text=y2title, font=dict(family=FONT, size=16))
    if xtitle: fig.update_layout(xaxis_title=dict(text=xtitle, font=dict(family=FONT, size=16)))
    for ax in yaxes:
        fa_axis(fig, ax, rng=yrange if ax == "y" else None, nd=nd)
    if y2title and "y2" not in yaxes: fa_axis(fig, "y2")
    return fig

def fa_hover(fig, nd=1, unit="", xname=None):
    """راهنمای شناور فارسی: مقدار هر سری با ارقام فارسی."""
    for tr in fig.data:
        if getattr(tr, "type", "") not in ("scatter", "bar"): continue
        if tr.y is None or tr.hoverinfo == "skip": continue
        cd = [fnum(v, nd) + unit for v in tr.y]
        tr.customdata = cd
        tr.hovertemplate = f"{tr.name or ''}: %{{customdata}}<extra></extra>"
    return fig

def xcat(fig, labels, n=14):
    """محور افقی دسته‌ای با تاریخ شمسی فارسی؛ فقط حدود n برچسب نمایش داده می‌شود."""
    labels = list(labels)
    if not labels: return fig
    idx = np.unique(np.linspace(0, len(labels) - 1, min(n, len(labels))).astype(int))
    fig.update_xaxes(type="category", categoryorder="array", categoryarray=labels,
                     tickmode="array", tickvals=[labels[i] for i in idx], ticktext=[labels[i] for i in idx], tickangle=-45)
    return fig
