"""
Alphora  -  Return & Risk Optimizer for the Pakistan Stock Exchange
Course: Mathematical Analysis for Finance (Project 3)

Live + historical PSX data (Yahoo Finance), expected returns, covariance matrix,
constrained portfolio optimization, risk analytics and wealth projection.
"""

import base64
import html as htmllib
import json

import numpy as np
import pandas as pd
import streamlit as st
from scipy.optimize import minimize

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
except ImportError:
    go = None

try:
    import yfinance as yf
except ImportError:
    yf = None

def make_favicon():
    """Small logo for the browser tab (falls back to an emoji)."""
    try:
        from PIL import Image, ImageDraw
        size = 128
        img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        d.rounded_rectangle((0, 0, size - 1, size - 1), radius=32, fill=(16, 185, 129, 255))
        pts = [(24, 92), (48, 66), (68, 82), (104, 38)]
        d.line(pts, fill=(255, 255, 255, 255), width=11, joint="curve")
        x, y = pts[0]
        d.ellipse((x - 7, y - 7, x + 7, y + 7), fill=(255, 255, 255, 255))
        x, y = pts[-1]
        d.ellipse((x - 11, y - 11, x + 11, y + 11), fill=(251, 191, 36, 255))
        return img
    except Exception:
        return "📈"


st.set_page_config(page_title="Alphora", page_icon=make_favicon(), layout="wide",
                   initial_sidebar_state="expanded")

if go is None:
    st.error("The 'plotly' library is not installed. Run this in the terminal: "
             "python -m pip install plotly")
    st.stop()

TRADING_DAYS = 252
LIVE = "Live PSX data (Yahoo Finance)"
PRACTICE = "Practice data (offline)"
UPLOAD = "Upload my own CSV"

GREEN, RED, BLUE, GOLD, CYAN = "#10b981", "#ef4444", "#3b82f6", "#f59e0b", "#22d3ee"
PANEL = "#0d1628"
PALETTE = ["#10b981", "#3b82f6", "#f59e0b", "#ec4899", "#22d3ee", "#a3e635",
           "#f97316", "#8b5cf6", "#14b8a6", "#eab308", "#ef4444", "#60a5fa"]

LOGO_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">'
    '<defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1">'
    '<stop offset="0" stop-color="#10b981"/><stop offset="1" stop-color="#0891b2"/>'
    '</linearGradient></defs>'
    '<rect width="64" height="64" rx="16" fill="url(#g)"/>'
    '<polyline points="12,46 24,33 34,41 52,19" fill="none" stroke="#ffffff" '
    'stroke-width="5.5" stroke-linecap="round" stroke-linejoin="round"/>'
    '<circle cx="52" cy="19" r="5.5" fill="#fbbf24"/>'
    '<circle cx="12" cy="46" r="3.5" fill="#ffffff"/></svg>'
)
LOGO_URI = "data:image/svg+xml;base64," + base64.b64encode(LOGO_SVG.encode()).decode()

# ------------------------------------------------------------------
# 1. LOOK AND FEEL (CSS)
# ------------------------------------------------------------------
CSS = """
<style>
.stApp{background:radial-gradient(1100px 520px at 92% -10%,#10335a 0%,transparent 55%),
radial-gradient(900px 500px at -8% 8%,#0e3b3a 0%,transparent 50%),#080e1a;}
[data-testid="stHeader"]{background:transparent;}
footer{visibility:hidden;}
.block-container{max-width:1500px;padding-top:2.2rem;padding-bottom:2rem;}
.stApp,.stApp p,.stApp li,.stApp label,.stMarkdown{color:#cbd5e1;}
h1,h2,h3,h4{color:#f8fafc !important;}
[data-testid="stSidebar"]{background:#09111f;border-right:1px solid #1b2a44;}
[data-testid="stSidebar"] label,[data-testid="stSidebar"] p,[data-testid="stSidebar"] span{color:#e2e8f0;}
div[data-baseweb="select"]>div,div[data-baseweb="input"]>div,.stNumberInput input{
background:#0f1a2e !important;color:#e2e8f0 !important;border-color:#26354f !important;}
div[data-baseweb="select"] span{color:#e2e8f0 !important;}
span[data-baseweb="tag"]{background:#0e7490 !important;}
div[data-baseweb="popover"] ul,div[data-baseweb="popover"] > div{background-color:#101c33 !important;}
div[data-baseweb="popover"] li,div[data-baseweb="popover"] li *{color:#e2e8f0 !important;}
.stButton>button,.stDownloadButton>button{background:linear-gradient(90deg,#059669,#0d9488);
color:#fff;border:none;border-radius:10px;font-weight:600;padding:.5rem 1rem;}
.stButton>button:hover,.stDownloadButton>button:hover{filter:brightness(1.12);color:#fff;}
.stTabs [data-baseweb="tab-list"]{gap:6px;background:#0d1628;padding:6px;border-radius:12px;border:1px solid #1f2d47;}
.stTabs [data-baseweb="tab"]{height:42px;border-radius:9px;padding:0 20px;color:#94a3b8;font-weight:600;}
.stTabs [aria-selected="true"]{background:linear-gradient(90deg,#059669,#0d9488);color:#fff !important;}
.stTabs [data-baseweb="tab-highlight"],.stTabs [data-baseweb="tab-border"]{display:none;}
div[data-testid="stPlotlyChart"]{border-radius:14px;overflow:hidden;border:1px solid #1f2d47;}
.side-brand{font-size:22px;font-weight:800;color:#f8fafc;letter-spacing:.5px;margin-bottom:2px;}
.side-brand span{color:#10b981;}
.side-sub{font-size:11px;color:#7c8ca8;letter-spacing:1.5px;margin-bottom:10px;}
.brand-row,.side-row{display:flex;align-items:center;gap:14px;}
.logo{width:58px;height:58px;border-radius:15px;}
.logo-sm{width:38px;height:38px;border-radius:10px;}
.side-row{margin-bottom:10px;}
.hero{display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px;
padding:20px 26px;border-radius:18px;margin-bottom:12px;border:1px solid #1f3a55;
background:linear-gradient(115deg,#0c2a3f 0%,#0d1f38 55%,#0b3a38 100%);}
.brand{font-size:34px;font-weight:800;color:#f8fafc;letter-spacing:1px;line-height:1.1;}
.brand span{color:#10b981;}
.tag{color:#9fb3cf;font-size:14px;margin-top:4px;}
.badges{display:flex;gap:8px;flex-wrap:wrap;}
.badge{background:#0f2238;border:1px solid #28435f;color:#cfe0f5;padding:6px 12px;border-radius:999px;font-size:12px;font-weight:600;}
.badge.live{border-color:#0f766e;color:#5eead4;}
.badge.warn{border-color:#92400e;color:#fbbf24;}
.badge i{display:inline-block;width:8px;height:8px;border-radius:50%;background:#10b981;margin-right:7px;animation:pulse 1.6s infinite;}
@keyframes pulse{0%{box-shadow:0 0 0 0 rgba(16,185,129,.7);}70%{box-shadow:0 0 0 8px rgba(16,185,129,0);}100%{box-shadow:0 0 0 0 rgba(16,185,129,0);}}
.ticker{overflow:hidden;white-space:nowrap;background:#0d1628;border:1px solid #1f2d47;border-radius:12px;padding:10px 0;margin-bottom:14px;}
.ticker-track{display:inline-block;animation:scroll 45s linear infinite;}
.ticker:hover .ticker-track{animation-play-state:paused;}
@keyframes scroll{from{transform:translateX(0);}to{transform:translateX(-50%);}}
.tick{display:inline-block;margin:0 22px;font-size:13px;color:#cbd5e1;}
.tick b{color:#f8fafc;margin-right:6px;}
.up{color:#34d399;font-weight:600;}.down{color:#f87171;font-weight:600;}
.kpi{background:linear-gradient(145deg,#111d35,#0c1527);border:1px solid #1f2d47;border-radius:14px;padding:16px 18px;min-height:112px;}
.kpi-label{color:#8ea0bd;font-size:11px;letter-spacing:.8px;text-transform:uppercase;font-weight:600;}
.kpi-value{color:#f8fafc;font-size:28px;font-weight:800;margin-top:6px;}
.kpi-note{color:#6f819f;font-size:12px;margin-top:4px;}
.sec{font-size:18px;font-weight:700;color:#f1f5f9;margin:20px 0 8px;}
.sec span{display:block;font-size:12px;font-weight:400;color:#7c8ca8;margin-top:2px;}
.tbl-wrap{overflow-x:auto;border:1px solid #1f2d47;border-radius:12px;background:#0d1628;margin:6px 0 16px;}
.tbl{width:100%;border-collapse:collapse;font-size:13px;}
.tbl th{background:#12203a;color:#93a4bf;text-align:left;padding:10px 12px;font-weight:600;white-space:nowrap;}
.tbl td{padding:9px 12px;border-top:1px solid #182540;color:#dbe4f3;white-space:nowrap;}
.tbl td.num{text-align:right;font-variant-numeric:tabular-nums;}
.tbl tr:hover td{background:#122039;}
.tbl td.pos{color:#34d399;font-weight:600;}.tbl td.neg{color:#f87171;font-weight:600;}
.note{color:#7c8ca8;font-size:12px;margin-top:6px;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# ------------------------------------------------------------------
# 2. PSX STOCK LIST  (symbol: company name, sector)
# ------------------------------------------------------------------
PSX = {
    "OGDC": ("Oil & Gas Development Company", "Oil & Gas"),
    "PPL": ("Pakistan Petroleum Limited", "Oil & Gas"),
    "POL": ("Pakistan Oilfields Limited", "Oil & Gas"),
    "MARI": ("Mari Energies (Mari Petroleum)", "Oil & Gas"),
    "PSO": ("Pakistan State Oil", "Oil Marketing"),
    "ATRL": ("Attock Refinery Limited", "Refinery"),
    "HUBC": ("Hub Power Company", "Power"),
    "MEBL": ("Meezan Bank", "Banking"),
    "HBL": ("Habib Bank Limited", "Banking"),
    "UBL": ("United Bank Limited", "Banking"),
    "MCB": ("MCB Bank", "Banking"),
    "BAFL": ("Bank Alfalah", "Banking"),
    "LUCK": ("Lucky Cement", "Cement"),
    "DGKC": ("D.G. Khan Cement", "Cement"),
    "MLCF": ("Maple Leaf Cement", "Cement"),
    "FCCL": ("Fauji Cement", "Cement"),
    "FFC": ("Fauji Fertilizer Company", "Fertilizer"),
    "EFERT": ("Engro Fertilizers", "Fertilizer"),
    "ENGRO": ("Engro Corporation", "Conglomerate"),
    "EPCL": ("Engro Polymer & Chemicals", "Chemicals"),
    "SYS": ("Systems Limited", "Technology"),
    "TRG": ("TRG Pakistan", "Technology"),
    "NESTLE": ("Nestle Pakistan", "Food"),
}
DEFAULT_STOCKS = ["OGDC", "MEBL", "SYS", "LUCK", "FFC", "HUBC"]


def company(sym):
    if sym in PSX:
        return PSX[sym][0]
    return st.session_state.get("meta", {}).get(sym, [sym, "Other"])[0]


def sector(sym):
    if sym in PSX:
        return PSX[sym][1]
    return st.session_state.get("meta", {}).get(sym, [sym, "Other"])[1]


def nice_label(sym):
    name = company(sym)
    return f"{sym} - {name} ({sector(sym)})" if name != sym else sym


# ------------------------------------------------------------------
# 2b. MY OWN STOCKS (saved in a small file next to app.py)
# ------------------------------------------------------------------
MY_FILE = "alphora_my_stocks.json"


def load_my_stocks():
    try:
        with open(MY_FILE) as f:
            d = json.load(f)
        symbols = [x for x in d.get("symbols", []) if isinstance(x, str)]
        meta = {k: v for k, v in d.get("meta", {}).items() if isinstance(v, list) and len(v) == 2}
        return symbols, meta
    except Exception:
        return [], {}


def save_my_stocks():
    try:
        with open(MY_FILE, "w") as f:
            json.dump({"symbols": st.session_state["custom"],
                       "meta": st.session_state["meta"]}, f)
    except Exception:
        pass


def parse_symbols(text):
    cleaned = str(text or "").upper().replace(".KA", "").replace(";", ",").replace(" ", ",")
    items = [x.strip() for x in cleaned.split(",") if x.strip()]
    return [x for x in dict.fromkeys(items) if x.isalnum()]


def check_symbol(sym):
    """Check that Yahoo has live data for a PSX symbol. Returns (rows, name, sector, problem)."""
    if yf is None:
        return 0, sym, "Other", "the 'yfinance' library is not installed."
    try:
        d = yf.download(sym + ".KA", period="1y", auto_adjust=True,
                        progress=False, threads=False)
        if d is None or d.empty:
            return 0, sym, "Other", "Yahoo Finance has no price data for this symbol. Check the spelling."
        close = d["Close"]
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
        rows = int(close.count())
    except Exception as error:
        return 0, sym, "Other", f"download failed ({error})."
    if rows < 60:
        return rows, sym, "Other", f"only {rows} days of data found, at least 60 are needed."
    name, sec = sym, "Other"
    try:
        info = yf.Ticker(sym + ".KA").info
        name = info.get("longName") or info.get("shortName") or sym
        sec = info.get("sector") or info.get("industry") or "Other"
    except Exception:
        pass
    return rows, name, sec, ""


def add_stock_callback():
    live = st.session_state.get("source") == LIVE
    messages = []
    for sym in parse_symbols(st.session_state.get("new_sym", "")):
        if sym in PSX or sym in st.session_state["custom"]:
            messages.append(("info", f"{sym} is already in your list and has been selected."))
        else:
            if live:
                rows, name, sec, problem = check_symbol(sym)
                if problem:
                    messages.append(("error", f"{sym} was not added: {problem}"))
                    continue
                messages.append(("success", f"{sym} added ({name}). {rows} days of live data found."))
            else:
                name, sec = sym, "Other"
                messages.append(("success", f"{sym} added."))
            st.session_state["custom"].append(sym)
            st.session_state["meta"][sym] = [name, sec]
        selected = list(st.session_state.get("chosen", []))
        if sym not in selected:
            selected.append(sym)
        st.session_state["chosen"] = selected
    save_my_stocks()
    st.session_state["add_msgs"] = messages
    st.session_state["new_sym"] = ""


def remove_stock(sym):
    st.session_state["custom"] = [x for x in st.session_state["custom"] if x != sym]
    st.session_state["meta"].pop(sym, None)
    st.session_state["chosen"] = [x for x in st.session_state.get("chosen", []) if x != sym]
    save_my_stocks()


# ------------------------------------------------------------------
# 3. DATA
# ------------------------------------------------------------------
def _download_close(tickers, period):
    """Download closing prices for a list of Yahoo tickers. Returns a DataFrame or None."""
    try:
        data = yf.download(tickers, period=period, auto_adjust=True,
                           progress=False, threads=False)
    except Exception:
        return None
    if data is None or data.empty:
        return None
    close = data["Close"]
    if isinstance(close, pd.Series):
        close = close.to_frame(name=tickers[0])
    close = close.rename(columns=lambda c: str(c).replace(".KA", ""))
    close = close.apply(pd.to_numeric, errors="coerce")
    close.index = pd.to_datetime(close.index).tz_localize(None)
    return close


@st.cache_data(ttl=300, show_spinner=False)
def fetch_psx(symbols, period):
    """Download daily prices (PKR). A stock with too little data is retried on its own."""
    close = _download_close([s + ".KA" for s in symbols], period)
    if close is None:
        close = pd.DataFrame()
    for s in symbols:
        have = int(close[s].count()) if s in close.columns else 0
        attempt = 0
        while have < 60 and attempt < 2:
            attempt += 1
            one = _download_close([s + ".KA"], period)
            if one is not None and s in one.columns and one[s].count() > have:
                if close.empty:
                    close = one[[s]].copy()
                else:
                    close = close.drop(columns=[s], errors="ignore").join(one[[s]], how="outer")
                have = int(close[s].count())
    if close.empty or close.dropna(how="all").empty:
        raise ValueError("Yahoo Finance returned no data. Check your internet connection.")
    keep = [s for s in symbols if s in close.columns]
    close = close.sort_index()[keep]
    counts = {s: (int(close[s].count()) if s in close.columns else 0) for s in symbols}
    return close.dropna(how="all"), pd.Timestamp.now(), counts


@st.cache_data(ttl=300, show_spinner=False)
def fetch_ohlc(symbol, period):
    """Open/High/Low/Close/Volume of one stock for the candlestick chart."""
    try:
        d = yf.download(symbol + ".KA", period=period, auto_adjust=True,
                        progress=False, threads=False)
        if d is None or d.empty:
            return None
        if isinstance(d.columns, pd.MultiIndex):
            d.columns = d.columns.get_level_values(0)
        d = d[["Open", "High", "Low", "Close", "Volume"]].apply(pd.to_numeric, errors="coerce").dropna()
        d.index = pd.to_datetime(d.index).tz_localize(None)
        return d if len(d) > 20 else None
    except Exception:
        return None


@st.cache_data(ttl=300, show_spinner=False)
def fetch_kse100(period):
    """KSE-100 index for comparison. Returns None if unavailable."""
    try:
        d = yf.download("^KSE", period=period, auto_adjust=True,
                        progress=False, threads=False)
        s = d["Close"]
        if isinstance(s, pd.DataFrame):
            s = s.iloc[:, 0]
        s = s.dropna()
        s.index = pd.to_datetime(s.index).tz_localize(None)
        return s if len(s) > 10 else None
    except Exception:
        return None


def make_practice_prices(symbols):
    """Synthetic prices for offline practice (NOT real market data)."""
    rng = np.random.default_rng(7)
    n = len(symbols)
    daily_mean = rng.uniform(0.0003, 0.0009, n)
    daily_vol = rng.uniform(0.012, 0.022, n)
    corr = 0.35 * np.ones((n, n)) + 0.65 * np.eye(n)
    cov = np.outer(daily_vol, daily_vol) * corr
    daily = rng.multivariate_normal(daily_mean, cov, size=750)
    prices = 100 * np.cumprod(1 + daily, axis=0)
    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=750)
    return pd.DataFrame(prices, index=dates, columns=list(symbols))


def read_uploaded_prices(file):
    """CSV format: first column = date, other columns = price of each stock."""
    df = pd.read_csv(file, index_col=0, parse_dates=True)
    df = df.apply(pd.to_numeric, errors="coerce")
    return df.sort_index()


def clean_prices(raw, min_rows=60):
    good = [c for c in raw.columns if raw[c].count() >= min_rows]
    dropped = [c for c in raw.columns if c not in good]
    return raw[good].dropna(), dropped


def asset_statistics(prices):
    returns = prices.pct_change().dropna()
    mu = returns.mean().to_numpy() * TRADING_DAYS
    cov = returns.cov().to_numpy() * TRADING_DAYS
    return returns, mu, cov


# ------------------------------------------------------------------
# 4. PORTFOLIO MATHS
# ------------------------------------------------------------------
def p_return(w, mu):
    return float(w @ mu)


def p_risk(w, cov):
    return float(np.sqrt(max(w @ cov @ w, 0.0)))


def p_sharpe(w, mu, cov, rf):
    risk = p_risk(w, cov)
    return (p_return(w, mu) - rf) / risk if risk > 1e-12 else np.nan


def effective_n(w):
    return float(1.0 / np.sum(w ** 2))


def risk_contribution(w, cov):
    total = w @ cov @ w
    return w * (cov @ w) / total


# ------------------------------------------------------------------
# 5. OPTIMIZATION
# ------------------------------------------------------------------
def solve(objective, n, low, high, extra_constraints=None):
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    if extra_constraints:
        constraints += extra_constraints
    result = minimize(
        objective,
        x0=np.full(n, 1.0 / n),
        method="SLSQP",
        bounds=[(low, high)] * n,
        constraints=constraints,
        options={"maxiter": 500, "ftol": 1e-10},
    )
    if not result.success:
        return None
    return np.clip(result.x, low, high)


def min_variance_portfolio(mu, cov, low, high):
    return solve(lambda w: w @ cov @ w, len(mu), low, high)


def max_return_portfolio(mu, cov, low, high):
    return solve(lambda w: -(w @ mu), len(mu), low, high)


def max_sharpe_portfolio(mu, cov, rf, low, high):
    def negative_sharpe(w):
        return -(w @ mu - rf) / np.sqrt(w @ cov @ w + 1e-12)
    return solve(negative_sharpe, len(mu), low, high)


def portfolio_for_target(mu, cov, target, low, high):
    hit_target = [{"type": "eq", "fun": lambda w: w @ mu - target}]
    return solve(lambda w: w @ cov @ w, len(mu), low, high, hit_target)


def build_frontier(mu, cov, low, high, points=30):
    w_low = min_variance_portfolio(mu, cov, low, high)
    w_top = max_return_portfolio(mu, cov, low, high)
    if w_low is None or w_top is None:
        return None
    r_low, r_top = p_return(w_low, mu), p_return(w_top, mu)
    found = []
    for step in np.linspace(0, 0.999, points):
        target = r_low + (r_top - r_low) * step
        w = portfolio_for_target(mu, cov, target, low, high)
        if w is not None:
            found.append(w)
    return w_low, w_top, found


def random_portfolios(n, low, high, count=3000):
    rng = np.random.default_rng(1)
    draws = rng.dirichlet(np.ones(n), size=count)
    ok = np.all((draws >= low - 1e-9) & (draws <= high + 1e-9), axis=1)
    return draws[ok]


# ------------------------------------------------------------------
# 6. TABLES AND HTML HELPERS
# ------------------------------------------------------------------
def latest_quotes(raw):
    rows = []
    for s in raw.columns:
        series = raw[s].dropna()
        if len(series) < 2:
            continue
        rows.append({
            "Symbol": s,
            "Company": company(s),
            "Sector": sector(s),
            "Latest price (PKR)": round(float(series.iloc[-1]), 2),
            "Change vs previous close (%)": round(float(series.iloc[-1] / series.iloc[-2] - 1) * 100, 2),
            "Price date": series.index[-1].strftime("%d %b %Y"),
        })
    return pd.DataFrame(rows)


def history_table(prices):
    rows = []
    for s in prices.columns:
        p = prices[s]
        r = p.pct_change().dropna()

        def over(days):
            return round(float(p.iloc[-1] / p.iloc[-days - 1] - 1) * 100, 2) if len(p) > days else np.nan

        rows.append({
            "Symbol": s,
            "Company": company(s),
            "1 month (%)": over(21),
            "6 months (%)": over(126),
            "1 year (%)": over(252),
            "Whole period (%)": round(float(p.iloc[-1] / p.iloc[0] - 1) * 100, 2),
            "Volatility (%/yr)": round(float(r.std() * np.sqrt(TRADING_DAYS)) * 100, 2),
            "Worst fall from peak (%)": round(float((p / p.cummax() - 1).min()) * 100, 2),
            "Best day (%)": round(float(r.max()) * 100, 2),
            "Worst day (%)": round(float(r.min()) * 100, 2),
        })
    return pd.DataFrame(rows)


def html_table(df, signed=()):
    head = "".join(f"<th>{htmllib.escape(str(c))}</th>" for c in df.columns)
    body = ""
    for i in range(len(df)):
        cells = ""
        for c in df.columns:
            v = df[c].iloc[i]
            if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
                if pd.isna(v):
                    cells += '<td class="num">-</td>'
                    continue
                txt = f"{int(v):,}" if isinstance(v, (int, np.integer)) else f"{v:,.2f}"
                cls = ("pos" if v >= 0 else "neg") if c in signed else ""
                cells += f'<td class="num {cls}">{txt}</td>'
            else:
                cells += f"<td>{htmllib.escape(str(v))}</td>"
        body += f"<tr>{cells}</tr>"
    st.markdown(f'<div class="tbl-wrap"><table class="tbl"><thead><tr>{head}</tr></thead>'
                f'<tbody>{body}</tbody></table></div>', unsafe_allow_html=True)


def kpi(label, value, note="", accent=GREEN):
    return (f'<div class="kpi" style="border-top:3px solid {accent}">'
            f'<div class="kpi-label">{label}</div>'
            f'<div class="kpi-value">{value}</div>'
            f'<div class="kpi-note">{note}</div></div>')


def kpi_row(cards):
    cols = st.columns(len(cards))
    for col, card in zip(cols, cards):
        col.markdown(card, unsafe_allow_html=True)


def section(title, sub=""):
    sub_html = f"<span>{sub}</span>" if sub else ""
    st.markdown(f'<div class="sec">{title}{sub_html}</div>', unsafe_allow_html=True)


def ticker_strip(quotes):
    items = ""
    for i in range(len(quotes)):
        ch = float(quotes["Change vs previous close (%)"].iloc[i])
        cls = "up" if ch >= 0 else "down"
        arrow = "▲" if ch >= 0 else "▼"
        items += (f'<span class="tick"><b>{quotes["Symbol"].iloc[i]}</b>'
                  f'{quotes["Latest price (PKR)"].iloc[i]:,.2f} '
                  f'<span class="{cls}">{arrow} {abs(ch):.2f}%</span></span>')
    half = items * 3
    st.markdown(f'<div class="ticker"><div class="ticker-track">{half}{half}</div></div>',
                unsafe_allow_html=True)


def rgba(hex_color, alpha):
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


# ------------------------------------------------------------------
# 7. CHART HELPERS
# ------------------------------------------------------------------
RANGE_SELECTOR = dict(
    buttons=[
        dict(count=1, label="1M", step="month", stepmode="backward"),
        dict(count=3, label="3M", step="month", stepmode="backward"),
        dict(count=6, label="6M", step="month", stepmode="backward"),
        dict(count=1, label="1Y", step="year", stepmode="backward"),
        dict(step="all", label="All"),
    ],
    bgcolor="#12203a", activecolor="#0d9488", font=dict(color="#e2e8f0"),
)


def style(fig, height=420, top=20):
    fig.update_layout(
        paper_bgcolor=PANEL, plot_bgcolor=PANEL,
        font=dict(family="Segoe UI, Inter, sans-serif", color="#cbd5e1", size=12),
        height=height, margin=dict(l=14, r=14, t=top, b=64),
        hoverlabel=dict(bgcolor="#0b1424", font_color="#f1f5f9"),
        legend=dict(orientation="h", y=-0.15, bgcolor="rgba(0,0,0,0)"),
    )
    fig.update_xaxes(gridcolor="rgba(148,163,184,0.10)", zeroline=False)
    fig.update_yaxes(gridcolor="rgba(148,163,184,0.10)", zeroline=False)
    return fig


def show_chart(fig):
    cfg = {"displaylogo": False}
    try:
        major, minor = (int(x) for x in st.__version__.split(".")[:2])
        new_api = (major, minor) >= (1, 50)
    except Exception:
        new_api = False
    if new_api:
        try:
            st.plotly_chart(fig, width="stretch", theme=None, config=cfg)
            return
        except Exception:
            pass
    st.plotly_chart(fig, use_container_width=True, theme=None, config=cfg)


def donut(labels, values, colors, center_text):
    fig = go.Figure(go.Pie(
        labels=labels, values=values, hole=0.64, sort=False,
        marker=dict(colors=colors, line=dict(color=PANEL, width=3)),
        textinfo="percent", textfont=dict(color="#ffffff", size=12),
        hovertemplate="%{label}<br>%{percent}<extra></extra>",
    ))
    fig.update_layout(annotations=[dict(text=center_text, x=0.5, y=0.5, showarrow=False,
                                        font=dict(size=15, color="#f8fafc"))])
    fig = style(fig, 360)
    fig.update_layout(legend=dict(orientation="v", x=1.0, y=0.5, bgcolor="rgba(0,0,0,0)"))
    return fig


# ------------------------------------------------------------------
# 8. SIDEBAR
# ------------------------------------------------------------------
if "custom" not in st.session_state:
    saved_symbols, saved_meta = load_my_stocks()
    st.session_state["custom"] = saved_symbols
    st.session_state["meta"] = saved_meta
if "chosen" not in st.session_state:
    st.session_state["chosen"] = DEFAULT_STOCKS + [x for x in st.session_state["custom"]
                                                   if x not in DEFAULT_STOCKS]

st.sidebar.markdown(
    f'<div class="side-row"><img class="logo-sm" src="{LOGO_URI}"><div>'
    '<div class="side-brand">Alphora</div>'
    '<div class="side-sub">RETURN &amp; RISK OPTIMIZER</div></div></div>',
    unsafe_allow_html=True)

source = st.sidebar.radio("Data source", [LIVE, PRACTICE, UPLOAD], key="source")

period = "3y"
if source == LIVE:
    period = st.sidebar.selectbox("Past data to analyse", ["1y", "2y", "3y", "5y"], index=2)
    if st.sidebar.button("Refresh live data"):
        st.cache_data.clear()

uploaded_raw = None
if source == UPLOAD:
    uploaded = st.sidebar.file_uploader("Price file (CSV)", type="csv")
    if uploaded is None:
        st.info("Upload a CSV (first column = date, other columns = stock prices) "
                "or choose another data source.")
        st.stop()
    uploaded_raw = read_uploaded_prices(uploaded)
    options = list(uploaded_raw.columns)
    chosen = st.sidebar.multiselect("Choose stocks", options, default=options,
                                    key="chosen_csv", format_func=nice_label)
else:
    st.sidebar.markdown("**My portfolio: add your own stock**")
    st.sidebar.text_input("PSX symbol(s)", key="new_sym", placeholder="e.g. PAEL or KEL, SNGP")
    st.sidebar.button("➕ Add stock", on_click=add_stock_callback)
    for kind, message in st.session_state.pop("add_msgs", []):
        getattr(st.sidebar, kind)(message)

    options = list(PSX.keys()) + [x for x in st.session_state["custom"] if x not in PSX]
    st.session_state["chosen"] = [x for x in st.session_state["chosen"] if x in options]
    chosen = st.sidebar.multiselect("Choose stocks", options, key="chosen",
                                    format_func=nice_label)
    if st.session_state["custom"]:
        st.sidebar.caption("Your added stocks (click to remove):")
        for sym in st.session_state["custom"]:
            st.sidebar.button(f"✕ {sym}", key=f"rm_{sym}", on_click=remove_stock, args=(sym,))

st.sidebar.markdown("---")
rf = st.sidebar.number_input("Risk-free rate (% per year)", 0.0, 40.0, 10.0, 0.5) / 100
capital = st.sidebar.number_input("Capital to invest (PKR)", 1000, 1_000_000_000, 500_000, 50_000)
low = st.sidebar.slider("Minimum weight per stock (%)", 0, 20, 0) / 100
high = st.sidebar.slider("Maximum weight per stock (%)", 10, 100, 40, 5) / 100
appetite = st.sidebar.slider("Risk appetite (0 = safest, 100 = highest return)", 0, 100, 40)

# ------------------------------------------------------------------
# 9. LOAD DATA AND CHECK
# ------------------------------------------------------------------
if len(chosen) < 2:
    st.warning("Please select at least 2 stocks from the left panel.")
    st.stop()

if len(chosen) * low > 1 + 1e-9 or len(chosen) * high < 1 - 1e-9:
    st.error(f"With {len(chosen)} stocks, these weight limits cannot add up to 100%. "
             "Raise the maximum or lower the minimum.")
    st.stop()

fetched_at = None
counts = {}
if source == LIVE:
    if yf is None:
        st.error("The 'yfinance' library is not installed. Run this in the terminal: "
                 "python -m pip install yfinance")
        st.stop()
    try:
        with st.spinner("Downloading PSX prices..."):
            raw, fetched_at, counts = fetch_psx(tuple(chosen), period)
    except Exception as error:
        st.error(f"Could not download live data: {error}")
        st.info("Choose 'Practice data (offline)' in the left panel to keep working.")
        st.stop()
elif source == PRACTICE:
    raw = make_practice_prices(chosen)
else:
    raw = uploaded_raw[chosen]

prices, dropped = clean_prices(raw)
skipped = [x for x in chosen if x not in prices.columns]
if skipped:
    parts = []
    for x in skipped:
        k = counts.get(x, int(raw[x].count()) if x in raw.columns else 0)
        parts.append(f"{x} (no data from Yahoo Finance)" if k == 0
                     else f"{x} (only {k} days of data, 60 needed)")
    st.warning("Skipped: " + ", ".join(parts) +
               ". Try 'Refresh live data', a longer period, or remove them.")
if prices.shape[1] < 2 or len(prices) < 60:
    st.error("Not enough price data for at least 2 stocks. Try other stocks or a longer period.")
    st.stop()

symbols = list(prices.columns)
n = len(symbols)
if n * low > 1 + 1e-9 or n * high < 1 - 1e-9:
    st.error(f"Only {n} stocks have data, and these weight limits cannot add up to 100%. "
             "Raise the maximum weight.")
    st.stop()

returns, mu, cov = asset_statistics(prices)

result = build_frontier(mu, cov, low, high)
w_sharpe = max_sharpe_portfolio(mu, cov, rf, low, high)
if result is None or w_sharpe is None:
    st.error("The optimizer could not find a solution with these limits. Try wider limits.")
    st.stop()
w_minvar, w_maxret, frontier_weights = result
w_equal = np.full(n, 1.0 / n)

r_low, r_top = p_return(w_minvar, mu), p_return(w_maxret, mu)
target = r_low + (r_top - r_low) * (appetite / 100) * 0.999
w_mine = portfolio_for_target(mu, cov, target, low, high)
if w_mine is None:
    w_mine = w_minvar

strategies = {
    "Equal weight": w_equal,
    "Minimum risk": w_minvar,
    "Maximum Sharpe": w_sharpe,
    "Maximum return": w_maxret,
    "Your portfolio": w_mine,
}
color_of = {s: PALETTE[i % len(PALETTE)] for i, s in enumerate(symbols)}

ret, vol, sharpe = p_return(w_mine, mu), p_risk(w_mine, cov), p_sharpe(w_mine, mu, cov, rf)
effn = effective_n(w_mine)

# historical behaviour of the chosen portfolio (weights kept constant)
port_ret = pd.Series(returns.to_numpy() @ w_mine, index=returns.index)
cum = pd.concat([pd.Series([100.0], index=[prices.index[0]]), 100 * (1 + port_ret).cumprod()])
drawdown = (cum / cum.cummax() - 1) * 100
roll_vol = port_ret.rolling(30).std() * np.sqrt(TRADING_DAYS) * 100
loss = -port_ret.to_numpy()
var95 = float(np.quantile(loss, 0.95))
cvar95 = float(loss[loss >= var95].mean())
years_hist = len(port_ret) / TRADING_DAYS
total_ret = float(cum.iloc[-1] / 100 - 1)
cagr = float((cum.iloc[-1] / 100) ** (1 / years_hist) - 1) if cum.iloc[-1] > 0 and years_hist > 0 else np.nan

bench = None
if source == LIVE:
    bench = fetch_kse100(period)
    if bench is not None:
        bench = bench.reindex(prices.index, method="ffill").dropna()
        bench = bench / bench.iloc[0] * 100 if len(bench) > 10 else None

quotes = latest_quotes(raw[symbols])

# ------------------------------------------------------------------
# 10. HEADER
# ------------------------------------------------------------------
if source == LIVE:
    badge_src = '<span class="badge live"><i></i>LIVE · Yahoo Finance</span>'
elif source == PRACTICE:
    badge_src = '<span class="badge warn">PRACTICE DATA (synthetic)</span>'
else:
    badge_src = '<span class="badge">YOUR CSV FILE</span>'
badge_range = (f'<span class="badge">{prices.index[0].strftime("%d %b %Y")} → '
               f'{prices.index[-1].strftime("%d %b %Y")}</span>')
badge_n = f'<span class="badge">{n} stocks</span>'
badge_fetch = (f'<span class="badge">Fetched {fetched_at.strftime("%I:%M %p")}</span>'
               if fetched_at is not None else "")

st.markdown(
    f'<div class="hero"><div class="brand-row"><img class="logo" src="{LOGO_URI}"><div>'
    '<div class="brand">ALPH<span>ORA</span></div>'
    '<div class="tag">Return &amp; Risk Optimizer for the Pakistan Stock Exchange</div></div></div>'
    f'<div class="badges">{badge_src}{badge_range}{badge_n}{badge_fetch}</div></div>',
    unsafe_allow_html=True)

if len(quotes):
    ticker_strip(quotes)

tab_pulse, tab_hist, tab_opt, tab_mine = st.tabs(
    ["📊  Market Pulse", "🕰  History Lab", "🎯  Optimizer", "💼  My Portfolio"])

# ================= PAGE 1: MARKET PULSE =================
with tab_pulse:
    kpi_row([
        kpi("Expected return (yearly)", f"{ret * 100:.2f}%", "Your portfolio, from past data", GREEN),
        kpi("Risk (yearly volatility)", f"{vol * 100:.2f}%", "Standard deviation of returns", BLUE),
        kpi("Sharpe ratio", f"{sharpe:.2f}", f"Risk-free rate {rf * 100:.1f}%", GOLD),
        kpi("Diversification", f"{effn:.1f} / {n}", "Effective number of stocks", CYAN),
    ])

    left, right = st.columns([2.2, 1])
    with left:
        section("Price chart", "Candles, 20 and 50 day averages, and volume. Use the 1M-All buttons.")
        focus = st.selectbox("Stock to chart", symbols, format_func=nice_label)

        ohlc = fetch_ohlc(focus, period) if source == LIVE else None
        if ohlc is not None:
            close = ohlc["Close"]
            fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                                vertical_spacing=0.03, row_heights=[0.76, 0.24])
            fig.add_trace(go.Candlestick(
                x=ohlc.index, open=ohlc["Open"], high=ohlc["High"],
                low=ohlc["Low"], close=ohlc["Close"], name=focus,
                increasing_line_color=GREEN, decreasing_line_color=RED,
                increasing_fillcolor=GREEN, decreasing_fillcolor=RED), row=1, col=1)
            fig.add_trace(go.Scatter(x=close.index, y=close.rolling(20).mean(), name="MA 20",
                                     line=dict(color=GOLD, width=1.6)), row=1, col=1)
            fig.add_trace(go.Scatter(x=close.index, y=close.rolling(50).mean(), name="MA 50",
                                     line=dict(color=CYAN, width=1.6)), row=1, col=1)
            vol_colors = [GREEN if c >= o else RED for o, c in zip(ohlc["Open"], ohlc["Close"])]
            fig.add_trace(go.Bar(x=ohlc.index, y=ohlc["Volume"], marker_color=vol_colors,
                                 opacity=0.55, name="Volume"), row=2, col=1)
            fig.update_xaxes(rangeselector=RANGE_SELECTOR, row=1, col=1)
            fig.update_yaxes(title_text="Price (PKR)", row=1, col=1)
            fig.update_yaxes(title_text="Volume", row=2, col=1)
        else:
            close = prices[focus]
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=close.index, y=close, name=focus,
                                     line=dict(color=GREEN, width=2.2)))
            fig.add_trace(go.Scatter(x=close.index, y=close.rolling(20).mean(), name="MA 20",
                                     line=dict(color=GOLD, width=1.4)))
            fig.add_trace(go.Scatter(x=close.index, y=close.rolling(50).mean(), name="MA 50",
                                     line=dict(color=CYAN, width=1.4)))
            fig.update_xaxes(rangeselector=RANGE_SELECTOR)
            fig.update_yaxes(title_text="Price (PKR)")
        fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
        fig.update_layout(xaxis_rangeslider_visible=False, hovermode="x unified")
        show_chart(style(fig, 560, top=44))
        if source == LIVE and ohlc is None:
            st.caption("Candle data was not available for this stock, so a line chart is shown.")

    with right:
        section("Your allocation", "Share of capital in each stock")
        keep = [i for i in range(n) if w_mine[i] > 0.005]
        show_chart(donut([symbols[i] for i in keep], [w_mine[i] * 100 for i in keep],
                         [color_of[symbols[i]] for i in keep], f"Rs. {capital:,.0f}"))
        section("Top holdings")
        order = np.argsort(-w_mine)[:4]
        for i in order:
            st.markdown(
                f'<div class="kpi" style="min-height:0;padding:10px 14px;margin-bottom:8px;'
                f'border-left:3px solid {color_of[symbols[i]]}">'
                f'<b style="color:#f8fafc">{symbols[i]}</b> '
                f'<span style="float:right;color:#f8fafc;font-weight:700">{w_mine[i] * 100:.1f}%</span>'
                f'<div class="kpi-note">{htmllib.escape(company(symbols[i]))} · '
                f'Rs. {w_mine[i] * capital:,.0f}</div></div>', unsafe_allow_html=True)

    section("Today's movers", "Change versus the previous close")
    q = quotes.sort_values("Change vs previous close (%)")
    chg = q["Change vs previous close (%)"]
    fig = go.Figure(go.Bar(
        x=chg, y=q["Symbol"], orientation="h",
        marker_color=[GREEN if v >= 0 else RED for v in chg],
        text=[f"{v:+.2f}%" for v in chg], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}: %{x:+.2f}%<extra></extra>"))
    fig.update_xaxes(title_text="Change (%)")
    show_chart(style(fig, max(260, 46 * len(q) + 60)))

    section("All selected stocks", "Latest available price for each company")
    html_table(quotes, signed=["Change vs previous close (%)"])
    if source == LIVE:
        st.caption("Prices come from Yahoo Finance and may be delayed. PSX trades Monday to Friday. "
                   "Use 'Refresh live data' in the left panel for the newest prices.")

# ================= PAGE 2: HISTORY LAB =================
with tab_hist:
    kpi_row([
        kpi("Total return, whole period", f"{total_ret * 100:.1f}%",
            f"Your portfolio, {years_hist:.1f} years", GREEN),
        kpi("Average yearly growth", f"{cagr * 100:.1f}%" if np.isfinite(cagr) else "-",
            "Compound annual rate", BLUE),
        kpi("Worst fall from peak", f"{drawdown.min():.1f}%", "Maximum drawdown", RED),
        kpi("1-day loss risk (95%)", f"Rs. {max(var95, 0) * capital:,.0f}",
            f"Value at Risk · average bad day Rs. {max(cvar95, 0) * capital:,.0f}", GOLD),
    ])

    section("Growth of 100 PKR", "Your portfolio against each stock" +
            (" and the KSE-100 index" if bench is not None else ""))
    fig = go.Figure()
    rebased = prices / prices.iloc[0] * 100
    for s in symbols:
        fig.add_trace(go.Scatter(x=rebased.index, y=rebased[s], name=s, opacity=0.5,
                                 line=dict(color=color_of[s], width=1.2)))
    if bench is not None:
        fig.add_trace(go.Scatter(x=bench.index, y=bench, name="KSE-100 index",
                                 line=dict(color=GOLD, width=2.2, dash="dash")))
    fig.add_trace(go.Scatter(x=cum.index, y=cum, name="Your portfolio",
                             line=dict(color="#ffffff", width=3.6)))
    fig.update_xaxes(rangeselector=RANGE_SELECTOR, rangebreaks=[dict(bounds=["sat", "mon"])])
    fig.update_yaxes(title_text="Value (start = 100)")
    fig.update_layout(hovermode="x unified")
    show_chart(style(fig, 480, top=44))
    st.caption("The portfolio line keeps today's suggested weights constant through the past. "
               "It shows how this mix would have behaved, not what will happen next.")

    c1, c2 = st.columns(2)
    with c1:
        section("Return by time period", "How each stock did over 1 month, 6 months and 1 year")
        ht = history_table(prices)
        fig = go.Figure()
        for col, colr in [("1 month (%)", CYAN), ("6 months (%)", BLUE), ("1 year (%)", GREEN)]:
            fig.add_trace(go.Bar(x=ht["Symbol"], y=ht[col], name=col, marker_color=colr))
        fig.update_layout(barmode="group")
        fig.update_yaxes(title_text="Return (%)")
        show_chart(style(fig, 400))
    with c2:
        section("Underwater chart", "How far your portfolio sat below its previous peak")
        fig = go.Figure(go.Scatter(x=drawdown.index, y=drawdown, fill="tozeroy",
                                   line=dict(color=RED, width=1.5),
                                   fillcolor=rgba(RED, 0.25), name="Drawdown"))
        fig.update_yaxes(title_text="Below peak (%)")
        fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
        show_chart(style(fig, 400))

    c3, c4 = st.columns(2)
    with c3:
        section("Rolling 30-day risk", "Annualised volatility of your portfolio")
        fig = go.Figure(go.Scatter(x=roll_vol.index, y=roll_vol, name="30-day volatility",
                                   line=dict(color=BLUE, width=2)))
        fig.add_hline(y=vol * 100, line_dash="dot", line_color=GOLD,
                      annotation_text="Average", annotation_font_color=GOLD)
        fig.update_yaxes(title_text="Volatility (%)")
        fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
        show_chart(style(fig, 380))
    with c4:
        section("Daily return distribution", "The red line marks the 95% one-day loss level")
        fig = go.Figure(go.Histogram(x=port_ret * 100, nbinsx=50, marker_color=GREEN,
                                     opacity=0.85, name="Daily returns"))
        fig.add_vline(x=-var95 * 100, line_dash="dash", line_color=RED,
                      annotation_text="VaR 95%", annotation_font_color=RED)
        fig.update_xaxes(title_text="Daily return (%)")
        fig.update_yaxes(title_text="Number of days")
        show_chart(style(fig, 380))

    section("How the stocks move together", "Correlation of daily returns (1 = move identically)")
    corr = returns.corr().to_numpy()
    fig = go.Figure(go.Heatmap(
        z=corr, x=symbols, y=symbols, zmin=-1, zmax=1, colorscale="RdBu_r",
        text=np.round(corr, 2), texttemplate="%{text}", showscale=True,
        colorbar=dict(thickness=10)))
    fig.update_yaxes(autorange="reversed")
    show_chart(style(fig, 470))

    section("Detailed numbers")
    html_table(history_table(prices),
               signed=["1 month (%)", "6 months (%)", "1 year (%)", "Whole period (%)",
                       "Best day (%)", "Worst day (%)", "Worst fall from peak (%)"])

# ================= PAGE 3: OPTIMIZER =================
with tab_opt:
    kpi_row([
        kpi("Minimum risk portfolio", f"{p_risk(w_minvar, cov) * 100:.2f}% risk",
            f"Return {p_return(w_minvar, mu) * 100:.2f}%", GREEN),
        kpi("Best risk-adjusted (max Sharpe)", f"Sharpe {p_sharpe(w_sharpe, mu, cov, rf):.2f}",
            f"Return {p_return(w_sharpe, mu) * 100:.2f}% · risk {p_risk(w_sharpe, cov) * 100:.2f}%", GOLD),
        kpi("Highest return portfolio", f"{p_return(w_maxret, mu) * 100:.2f}%",
            f"Risk {p_risk(w_maxret, cov) * 100:.2f}%", RED),
        kpi("Weight limit per stock", f"{low * 100:.0f}% – {high * 100:.0f}%",
            "Set in the left panel", CYAN),
    ])

    section("Efficient frontier", "Each dot is a possible portfolio. The bright line is the best "
                                  "return you can get for each level of risk.")
    f_ret = np.array([p_return(w, mu) * 100 for w in frontier_weights])
    f_risk = np.array([p_risk(w, cov) * 100 for w in frontier_weights])
    cloud = random_portfolios(n, low, high)
    asset_risk = np.sqrt(np.diag(cov)) * 100

    fig = go.Figure()
    if len(cloud):
        c_ret = cloud @ mu * 100
        c_risk = np.sqrt(np.einsum("ij,jk,ik->i", cloud, cov, cloud)) * 100
        c_sharpe = (c_ret / 100 - rf) / (c_risk / 100)
        fig.add_trace(go.Scatter(
            x=c_risk, y=c_ret, mode="markers", name="Possible portfolios",
            marker=dict(size=5, color=c_sharpe, colorscale="Tealgrn", opacity=0.6,
                        showscale=True, colorbar=dict(title="Sharpe", thickness=10, len=0.6)),
            hovertemplate="Risk %{x:.2f}%<br>Return %{y:.2f}%<extra></extra>"))
    x_end = float(max(asset_risk.max(), f_risk.max())) * 1.05
    cal_x = np.array([0.0, x_end])
    cal_y = rf * 100 + p_sharpe(w_sharpe, mu, cov, rf) * cal_x
    fig.add_trace(go.Scatter(x=cal_x, y=cal_y, mode="lines", name="Capital allocation line",
                             line=dict(color=GOLD, width=1.6, dash="dash")))
    fig.add_trace(go.Scatter(x=f_risk, y=f_ret, mode="lines", name="Efficient frontier",
                             line=dict(color=GREEN, width=4)))
    fig.add_trace(go.Scatter(x=asset_risk, y=mu * 100, mode="markers+text", text=symbols,
                             textposition="top center", name="Single stocks",
                             marker=dict(symbol="diamond", size=10, color="#e2e8f0"),
                             textfont=dict(size=10, color="#e2e8f0")))
    for label, w, colr in [("Minimum risk", w_minvar, GREEN), ("Max Sharpe", w_sharpe, GOLD),
                           ("Equal weight", w_equal, BLUE), ("Your portfolio", w_mine, "#ffffff")]:
        fig.add_trace(go.Scatter(x=[p_risk(w, cov) * 100], y=[p_return(w, mu) * 100],
                                 mode="markers", name=label,
                                 marker=dict(symbol="star", size=18, color=colr,
                                             line=dict(color="#0b1220", width=1.5))))
    fig.update_xaxes(title_text="Risk (yearly volatility, %)", range=[0, x_end])
    fig.update_yaxes(title_text="Expected return (% per year)")
    show_chart(style(fig, 560))

    c1, c2 = st.columns(2)
    with c1:
        section("Return and risk by strategy")
        names = list(strategies.keys())
        fig = go.Figure()
        fig.add_trace(go.Bar(x=names, y=[p_return(strategies[k], mu) * 100 for k in names],
                             name="Return (%)", marker_color=GREEN))
        fig.add_trace(go.Bar(x=names, y=[p_risk(strategies[k], cov) * 100 for k in names],
                             name="Risk (%)", marker_color=BLUE))
        fig.update_layout(barmode="group")
        show_chart(style(fig, 380))
    with c2:
        section("Sharpe ratio by strategy", "Higher means more return for each unit of risk")
        sh = [p_sharpe(strategies[k], mu, cov, rf) for k in names]
        fig = go.Figure(go.Bar(x=names, y=sh, marker_color=[GOLD if v == max(sh) else "#475a7a" for v in sh],
                               text=[f"{v:.2f}" for v in sh], textposition="outside", cliponaxis=False))
        show_chart(style(fig, 380))

    c3, c4 = st.columns(2)
    with c3:
        section("What each strategy holds", "Stacked weights of every stock")
        fig = go.Figure()
        for i, s in enumerate(symbols):
            fig.add_trace(go.Bar(x=names, y=[strategies[k][i] * 100 for k in names],
                                 name=s, marker_color=color_of[s]))
        fig.update_layout(barmode="stack")
        fig.update_yaxes(title_text="Weight (%)")
        show_chart(style(fig, 420))
    with c4:
        section("How the mix changes along the frontier", "From the safest (left) to the riskiest (right)")
        fig = go.Figure()
        for i, s in enumerate(symbols):
            fig.add_trace(go.Scatter(x=f_risk, y=[w[i] * 100 for w in frontier_weights],
                                     mode="lines", stackgroup="one", name=s,
                                     line=dict(width=0.6, color=color_of[s])))
        fig.update_xaxes(title_text="Risk (%)")
        fig.update_yaxes(title_text="Weight (%)", range=[0, 100])
        show_chart(style(fig, 420))

    section("Strategy comparison table")
    rows = []
    for label, w in strategies.items():
        rows.append({
            "Strategy": label,
            "Return (%)": round(p_return(w, mu) * 100, 2),
            "Risk (%)": round(p_risk(w, cov) * 100, 2),
            "Sharpe": round(p_sharpe(w, mu, cov, rf), 3),
            "Effective no. of stocks": round(effective_n(w), 2),
        })
    html_table(pd.DataFrame(rows))

# ================= PAGE 4: MY PORTFOLIO =================
with tab_mine:
    st.caption("Move 'Risk appetite' in the left panel to slide along the efficient frontier. "
               "Everything on this page updates.")
    kpi_row([
        kpi("Capital", f"Rs. {capital:,.0f}", "Amount to invest", BLUE),
        kpi("Expected return", f"{ret * 100:.2f}%", "Per year", GREEN),
        kpi("Risk", f"{vol * 100:.2f}%", "Yearly volatility", RED),
        kpi("Sharpe ratio", f"{sharpe:.2f}", "Return per unit of risk", GOLD),
    ])

    prices_now = raw[symbols].ffill().iloc[-1].to_numpy()
    amount = w_mine * capital
    rc = risk_contribution(w_mine, cov)
    plan = pd.DataFrame({
        "Symbol": symbols,
        "Company": [company(s) for s in symbols],
        "Sector": [sector(s) for s in symbols],
        "Weight (%)": (w_mine * 100).round(2),
        "Amount (PKR)": np.round(amount).astype(int),
        "Latest price (PKR)": prices_now.round(2),
        "Approx. shares": np.floor(amount / prices_now).astype(int),
        "Share of total risk (%)": (rc * 100).round(2),
    })

    c1, c2 = st.columns(2)
    with c1:
        section("Allocation by stock")
        keep = [i for i in range(n) if w_mine[i] > 0.005]
        show_chart(donut([symbols[i] for i in keep], [w_mine[i] * 100 for i in keep],
                         [color_of[symbols[i]] for i in keep], f"{len(keep)} stocks"))
    with c2:
        section("Exposure by sector")
        by_sector = plan.groupby("Sector")["Weight (%)"].sum()
        by_sector = by_sector[by_sector > 0.5]
        sector_colors = [PALETTE[(i + 3) % len(PALETTE)] for i in range(len(by_sector))]
        show_chart(donut(list(by_sector.index), list(by_sector.values), sector_colors,
                         f"{len(by_sector)} sectors"))

    c3, c4 = st.columns(2)
    with c3:
        section("Weight versus share of risk",
                "A stock can create more risk than its weight suggests")
        fig = go.Figure()
        fig.add_trace(go.Bar(x=symbols, y=w_mine * 100, name="Weight (%)", marker_color=BLUE))
        fig.add_trace(go.Bar(x=symbols, y=rc * 100, name="Share of risk (%)", marker_color=RED))
        fig.update_layout(barmode="group")
        show_chart(style(fig, 380))
    with c4:
        section("Money in each stock (PKR)")
        order = np.argsort(amount)
        fig = go.Figure(go.Bar(
            x=amount[order], y=[symbols[i] for i in order], orientation="h",
            marker_color=[color_of[symbols[i]] for i in order],
            text=[f"Rs. {amount[i]:,.0f}" for i in order], textposition="outside", cliponaxis=False))
        fig.update_xaxes(range=[0, float(amount.max()) * 1.3])
        show_chart(style(fig, 380))

    section("Your investment plan", "Shares are rounded down to whole shares")
    html_table(plan)
    st.download_button("Download plan as CSV", plan.to_csv(index=False),
                       file_name="alphora_plan.csv", mime="text/csv")

    section("Where could your money be in the future?",
            "A statistical range built from your portfolio's return and risk")
    horizon = st.slider("Years ahead", 1, 15, 5)
    t = np.linspace(0, horizon, horizon * 12 + 1)
    drift = ret - 0.5 * vol ** 2

    def path(z):
        return capital * np.exp(drift * t + z * vol * np.sqrt(t))

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t, y=path(-1.2816), mode="lines", line=dict(width=0),
                             showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=t, y=path(1.2816), mode="lines", line=dict(width=0),
                             fill="tonexty", fillcolor=rgba(GREEN, 0.14), name="80% of outcomes"))
    fig.add_trace(go.Scatter(x=t, y=path(-0.6745), mode="lines", line=dict(width=0),
                             showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=t, y=path(0.6745), mode="lines", line=dict(width=0),
                             fill="tonexty", fillcolor=rgba(GREEN, 0.30), name="50% of outcomes"))
    fig.add_trace(go.Scatter(x=t, y=path(0), mode="lines", name="Middle outcome",
                             line=dict(color="#ffffff", width=3)))
    fig.add_hline(y=capital, line_dash="dot", line_color=GOLD,
                  annotation_text="Starting capital", annotation_font_color=GOLD)
    fig.update_xaxes(title_text="Years from today")
    fig.update_yaxes(title_text="Portfolio value (PKR)")
    show_chart(style(fig, 440))

    k1, k2, k3 = st.columns(3)
    k1.markdown(kpi(f"Low case after {horizon} years", f"Rs. {path(-1.2816)[-1]:,.0f}",
                    "1 in 10 outcomes is lower", RED), unsafe_allow_html=True)
    k2.markdown(kpi(f"Middle case after {horizon} years", f"Rs. {path(0)[-1]:,.0f}",
                    "Half of outcomes are higher", BLUE), unsafe_allow_html=True)
    k3.markdown(kpi(f"High case after {horizon} years", f"Rs. {path(1.2816)[-1]:,.0f}",
                    "1 in 10 outcomes is higher", GREEN), unsafe_allow_html=True)

    st.markdown('<div class="note">Expected returns are averages of past returns and are not a forecast. '
                'The projection ignores inflation, tax and fees. This is an educational tool, '
                'not investment advice.</div>', unsafe_allow_html=True)