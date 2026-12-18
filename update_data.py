"""به‌روزرسانی کامل داده‌ها:  python update_data.py  [--quick]
--quick : تاریخچه اوراق سررسیدشده را دوباره دانلود نمی‌کند (فقط داده‌های جدید).
هر منبع جداگانه اجرا می‌شود؛ اگر یکی شکست بخورد بقیه ادامه می‌یابند و داده قبلی حفظ می‌شود.
"""
import sys, traceback
quick = "--quick" in sys.argv

def step(name, fn):
    print(f"\n===== {name} =====", flush=True)
    try:
        fn(); print(f"✔ {name}")
    except Exception:
        print(f"✖ {name} ناموفق — داده قبلی حفظ شد"); traceback.print_exc()

from scrapers import tsetmc_bonds, market_macro, cbi_files, parse_cbi, cbi_cpi_all, parse_cpi_v2, parse_monetary_v2
step("TSETMC: اخزا و اراد", lambda: tsetmc_bonds.run(full=not quick))
step("tgju: ارز و طلا", market_macro.run_tgju)
step("TSETMC: شاخص کل", market_macro.run_tedpix)
step("بانک مرکزی: نرخ بین‌بانکی و کریدور (همهٔ سال‌ها)", market_macro.run_policy_rates_full)
step("BLS/FRED: CPI آمریکا", market_macro.run_us_cpi)
step("بانک مرکزی: همهٔ گزارش‌های ماهانهٔ CPI (همهٔ پایه‌ها)", cbi_cpi_all.crawl)
step("بانک مرکزی: پیوند زنجیره‌ای CPI به پایهٔ ۱۴۰۰", parse_cpi_v2.build_monthly)
step("بانک مرکزی: فایل‌های گزیدهٔ آمارهای پولی و بانکی", cbi_files.crawl_monetary)
step("بانک مرکزی: نقدینگی، پایهٔ پولی و تسهیلات (با کنترل کیفیت)", parse_monetary_v2.run)
step("بانک مرکزی: حساب‌های ملی فصلی", cbi_files.crawl_quarterly_na)
step("پردازش حساب‌های ملی فصلی", parse_cbi.parse_gdp)
from mci import build
step("ساخت پانل‌ها و پایگاه SQLite", build.build_panels)
print("\nپایان. داشبورد را با  python -m streamlit run app.py  اجرا کنید.")
