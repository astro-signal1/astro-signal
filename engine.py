#!/usr/bin/env python3
"""XAUUSD swing signal engine: trend + momentum checks, news filter,
auto-chosen SL/TP (ATR multiples), backtest win rate, Telegram alerts.
Run hourly (GitHub Actions). Writes docs/signals.json for the website."""
import argparse, datetime as dt, json, os, re
import urllib.parse, urllib.request, xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd

PIP = 0.10                    # 1 pip = $0.10 on XAUUSD
MIN_SCORE = 80                # 4 of 5 technical checks
COOLDOWN = 3                  # bars to wait after a trade closes
MAX_HOLD = 120                # bars (about 5 trading days)
MIN_TRADES = 15
GRID_SL = [1.0, 1.5, 2.0, 2.5]          # stop loss in ATR multiples
GRID_TP = [1.5, 2.0, 3.0, 4.0, 5.0]     # take profit in ATR multiples
DEFAULT = (1.5, 3.0)
SESSION_FILTER = os.environ.get("SESSION_FILTER", "on") != "off"
# Trade only in these local-time windows (daylight saving handled automatically)
SESSIONS = {"Cambodia": ("Asia/Phnom_Penh", 8, 17), "New York": ("America/New_York", 8, 17)}
SYMBOL = os.environ.get("SYMBOL", "GC=F")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "docs", "signals.json")
UP = ["rate cut", "cuts", "dovish", "weaker dollar", "dollar falls", "dollar slips", "war",
      "conflict", "tension", "sanction", "crisis", "safe haven", "central bank buying",
      "recession", "weak jobs", "soft jobs", "yields fall", "lower yields", "gold rises",
      "gold climbs", "gold jumps", "gold hits record"]
DN = ["rate hike", "hawkish", "higher for longer", "stronger dollar", "dollar rises",
      "dollar surges", "ceasefire", "peace", "strong jobs", "hot jobs", "yields rise",
      "higher yields", "outflows", "hotter than expected", "gold falls", "gold slips",
      "gold drops", "gold tumbles"]
EVENT = re.compile(r"fomc|cpi|nonfarm|nfp|fed decision|powell|jobs report|rate decision", re.I)
LABELS = {"trend": "Trend agrees (50 average vs 100 average)",
          "slope": "50 average has sloped the same way for 20 candles",
          "rsi": "Momentum agrees without being stretched",
          "stretch": "Price is near the 50 average, not chasing",
          "room": "Gold has moved enough lately to reach the target"}

def session_name(ts):
    for name, (tz, a, b) in SESSIONS.items():
        t = ts.astimezone(ZoneInfo(tz))
        if t.weekday() < 5 and a <= t.hour < b: return name
    return None

# ---------- indicators ----------
def prep(df):
    d = df.copy(); c = d["close"]
    for n in (20, 50, 100):
        d[f"e{n}"] = c.ewm(span=n, adjust=False).mean()
    ch = c.diff()
    g = ch.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    l = (-ch.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    d["rsi"] = (100 - 100 / (1 + g / l.replace(0, np.nan))).fillna(100)
    tr = pd.concat([d.high - d.low, (d.high - c.shift()).abs(), (d.low - c.shift()).abs()], axis=1).max(axis=1)
    d["atr"] = tr.ewm(alpha=1/14, adjust=False).mean()
    d["slope"] = d.e50 - d.e50.shift(20)
    d["range"] = d.high.rolling(100).max() - d.low.rolling(100).min()
    diff = d.e20 - d.e50
    d["cross"] = np.where((diff.shift() <= 0) & (diff > 0), 1, np.where((diff.shift() >= 0) & (diff < 0), -1, 0))
    return d

def passes(d, s):
    rsi = (d.rsi > 50) & (d.rsi < 68) if s > 0 else (d.rsi < 50) & (d.rsi > 32)
    return pd.DataFrame({"trend": s * (d.e50 - d.e100) > 0, "slope": s * d.slope > 0, "rsi": rsi,
                         "stretch": (d.close - d.e50).abs() < 1.5 * d.atr, "room": d.range >= 4 * d.atr})

def add_side(d):
    sc = np.where(d.cross == 1, passes(d, 1).sum(axis=1), np.where(d.cross == -1, passes(d, -1).sum(axis=1), 0)) * 20
    d["score"] = sc
    d["session"] = [session_name(t + pd.Timedelta(hours=1)) for t in d.index]   # signal fires at bar close
    d["side_all"] = np.where(sc >= MIN_SCORE, d.cross, 0)
    d["side"] = np.where(d.session.notna() | (not SESSION_FILTER), d.side_all, 0)
    return d

# ---------- backtest ----------
def backtest(d, sl_m, tp_m, col="side"):
    hi, lo, cl, at, sd = (d[k].values for k in ("high", "low", "close", "atr", col))
    n, i, out = len(d), 0, []
    while i < n - 1:
        s = sd[i]
        if s == 0 or np.isnan(at[i]):
            i += 1; continue
        e, risk = cl[i], sl_m * at[i]
        sl, tp = e - s * risk, e + s * tp_m * at[i]
        end = min(n, i + 1 + MAX_HOLD); r = None
        for j in range(i + 1, end):
            if (lo[j] <= sl) if s > 0 else (hi[j] >= sl): r = -1.0; break
            if (hi[j] >= tp) if s > 0 else (lo[j] <= tp): r = tp_m / sl_m; break
        if r is None:
            j = end - 1; r = s * (cl[j] - e) / risk
        out.append((r, r * risk / PIP)); i = j + COOLDOWN
    return out

def summarize(tr):
    if not tr: return {"trades": 0, "win_rate": None, "avg_r": None, "profit_factor": None, "net_pips": 0}
    r = np.array([t[0] for t in tr]); p = np.array([t[1] for t in tr])
    neg = abs(r[r < 0].sum())
    return {"trades": len(tr), "win_rate": round(float((r > 0).mean() * 100), 1), "avg_r": round(float(r.mean()), 3),
            "profit_factor": round(float(r[r > 0].sum() / neg), 2) if neg else None, "net_pips": int(p.sum())}

def optimize(d):
    cut = int(len(d) * 0.7); train, test = d.iloc[:cut], d.iloc[cut:]
    best, best_r = DEFAULT, -9
    for sl in GRID_SL:
        for tp in GRID_TP:
            s = summarize(backtest(train, sl, tp))
            if s["trades"] >= MIN_TRADES and s["avg_r"] > best_r: best, best_r = (sl, tp), s["avg_r"]
    tr, te = summarize(backtest(train, *best)), summarize(backtest(test, *best))
    te_all = summarize(backtest(test, *best, col="side_all"))
    edge = bool(te["trades"] >= 10 and te["avg_r"] is not None and te["avg_r"] > 0)
    return {"sl_atr": best[0], "tp_atr": best[1], "train": tr, "test": te, "test_no_filter": te_all, "edge": edge,
            "optimized": dt.datetime.now(dt.timezone.utc).isoformat()}

# ---------- news ----------
def fetch_news():
    url = "https://news.google.com/rss/search?" + urllib.parse.urlencode(
        {"q": "gold price when:2d", "hl": "en-US", "gl": "US", "ceid": "US:en"})
    items = []
    try:
        root = ET.fromstring(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=20).read())
        for it in root.iter("item"):
            t = it.findtext("title", ""); low = t.lower()
            u, dn = sum(w in low for w in UP), sum(w in low for w in DN)
            when = parsedate_to_datetime(it.findtext("pubDate")).astimezone(dt.timezone.utc)
            items.append({"title": t, "link": it.findtext("link", ""), "time": when.isoformat(),
                          "sentiment": "bull" if u > dn else "bear" if dn > u else "neu",
                          "event": bool(EVENT.search(t))})
            if len(items) >= 12: break
    except Exception as ex:
        print("news failed:", ex)
    sc = [{"bull": 1, "bear": -1, "neu": 0}[i["sentiment"]] for i in items]
    now = dt.datetime.now(dt.timezone.utc)
    event_soon = any(i["event"] and (now - dt.datetime.fromisoformat(i["time"])).total_seconds() < 7200 for i in items)
    return {"score": round(float(np.mean(sc)), 2) if sc else 0.0, "event_risk": event_soon, "items": items}

# ---------- data ----------
def fetch_prices():
    import yfinance as yf
    df = yf.download(SYMBOL, period="730d", interval="1h", progress=False, auto_adjust=False)
    if isinstance(df.columns, pd.MultiIndex): df.columns = df.columns.get_level_values(0)
    df = df.rename(columns=str.lower)[["open", "high", "low", "close"]].dropna()
    df.index = pd.to_datetime(df.index, utc=True)
    if df.index[-1] + pd.Timedelta(hours=1) > pd.Timestamp.now(tz="UTC"): df = df.iloc[:-1]
    return df

def demo_prices(n=12000, seed=7):
    rng = np.random.default_rng(seed); drift = np.cumsum(rng.normal(0, 0.05, n)) * 0
    reg = rng.choice([-1, 0, 1], size=n // 200 + 1); trend = np.repeat(reg, 200)[:n] * 0.6
    c = 3000 + np.cumsum(trend + rng.normal(0, 5, n))
    o = np.r_[c[0], c[:-1]]; h = np.maximum(o, c) + rng.random(n) * 3; l = np.minimum(o, c) - rng.random(n) * 3
    idx = pd.date_range(end=pd.Timestamp.now(tz="UTC").floor("h"), periods=n, freq="h")
    return pd.DataFrame({"open": o, "high": h, "low": l, "close": c}, index=idx)

# ---------- signals ----------
def make_signal(d, i, params, news):
    row = d.iloc[i]; s = int(row.side)
    if s == 0 or news["event_risk"] or s * news["score"] < -0.25: return None
    ck = passes(d.iloc[i:i + 1], s).iloc[0]
    risk = params["sl_atr"] * row.atr; e = float(row.close)
    return {"id": d.index[i].strftime("%Y%m%d%H"), "side": "BUY" if s > 0 else "SELL", "entry": round(e, 2),
            "sl": round(e - s * risk, 2), "tp": round(e + s * params["tp_atr"] * row.atr, 2),
            "sl_pips": int(round(risk / PIP)), "tp_pips": int(round(params["tp_atr"] * row.atr / PIP)),
            "score": int(row.score), "session": row.session, "news_score": news["score"], "bar_time": d.index[i].isoformat(),
            "why": [{"ok": bool(ck[k]), "t": LABELS[k]} for k in LABELS], "status": "open"}

def update_open(sig, d):
    after = d[d.index > pd.Timestamp(sig["bar_time"])]; b = 1 if sig["side"] == "BUY" else -1
    for t, r in after.iterrows():
        if (r.low <= sig["sl"]) if b > 0 else (r.high >= sig["sl"]):
            sig.update(status="sl", closed=t.isoformat(), result_pips=-sig["sl_pips"]); return True
        if (r.high >= sig["tp"]) if b > 0 else (r.low <= sig["tp"]):
            sig.update(status="tp", closed=t.isoformat(), result_pips=sig["tp_pips"]); return True
    return False

def telegram(text):
    tok, chat = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if not (tok and chat): print("telegram not configured:", text); return
    data = urllib.parse.urlencode({"chat_id": chat, "text": text, "parse_mode": "HTML"}).encode()
    try: urllib.request.urlopen(f"https://api.telegram.org/bot{tok}/sendMessage", data, timeout=20)
    except Exception as ex: print("telegram failed:", ex)

def live_stats(hist):
    w = sum(h["status"] == "tp" for h in hist); l = sum(h["status"] == "sl" for h in hist)
    return {"closed": w + l, "wins": w, "losses": l, "win_rate": round(w / (w + l) * 100, 1) if w + l else None,
            "net_pips": int(sum(h.get("result_pips", 0) for h in hist))}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--demo", action="store_true"); a = ap.parse_args()
    st = json.load(open(OUT)) if os.path.exists(OUT) and not a.demo else {"history": [], "open": None, "params": None}
    d = add_side(prep(demo_prices() if a.demo else fetch_prices()))
    news = {"score": 0.0, "event_risk": False, "items": []} if a.demo else fetch_news()
    p = st.get("params"); old = (not p) or (dt.datetime.now(dt.timezone.utc) - dt.datetime.fromisoformat(p["optimized"])).days >= 7
    if old: p = optimize(d.dropna(subset=["e100", "atr", "slope", "range"]))
    msgs = []
    o = st.get("open")
    if o and update_open(o, d):
        st["history"].insert(0, o); st["open"] = None
        msgs.append(f"{'✅ TARGET HIT' if o['status']=='tp' else '🛑 STOPPED OUT'} XAUUSD {o['side']} {o['result_pips']:+d} pips")
    last = len(d) - 1; recent = st["history"][0] if st["history"] else None
    cooled = not recent or (d.index[-1] - pd.Timestamp(recent["closed"])) > pd.Timedelta(hours=COOLDOWN)
    if not st.get("open") and p["edge"] and cooled:
        s = make_signal(d, last, p, news)
        if s:
            st["open"] = s
            msgs.append(f"📈 <b>XAUUSD {s['side']}</b> (swing)\nEntry {s['entry']}\nSL {s['sl']} ({s['sl_pips']} pips)\nTP {s['tp']} ({s['tp_pips']} pips)\n{s['session']} session · quality {s['score']}/100 · news {s['news_score']:+.1f}\nBacktest win rate {p['test']['win_rate']}%")
    lean = 1 if d.iloc[-1].e20 > d.iloc[-1].e50 else -1; ck = passes(d.iloc[-1:], lean).iloc[0]
    st.update({"updated": dt.datetime.now(dt.timezone.utc).isoformat(), "demo": a.demo, "symbol": SYMBOL,
               "price": round(float(d.close.iloc[-1]), 2), "params": p,
               "status": "active" if p["edge"] else "paused",
               "session": {"filter": SESSION_FILTER, "now": session_name(dt.datetime.now(dt.timezone.utc)),
                           "windows": {k: [v[0], v[1], v[2]] for k, v in SESSIONS.items()}},
               "live": live_stats(st["history"]), "news": news, "history": st["history"][:50],
               "lean": "BUY" if lean > 0 else "SELL",
               "checks_now": [{"ok": bool(ck[k]), "t": LABELS[k]} for k in LABELS],
               "series": [round(float(x), 2) for x in d.close.iloc[-150:]]})
    os.makedirs(os.path.dirname(OUT), exist_ok=True); json.dump(st, open(OUT, "w"), indent=1)
    for m in msgs: telegram(m)
    print(json.dumps({k: st[k] for k in ("status", "price", "params", "live")}, indent=1))

if __name__ == "__main__":
    main()
