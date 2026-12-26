import os

import numpy as np
import pandas as pd


def _parse_hours(spec: str):
    hours = set()
    for part in spec.split(","):
        part = part.strip()
        if part.isdigit():
            hours.add(int(part))
    return hours


# أقل مسافة للستوب (٪ من السعر). تحتها وكيل المخاطر يصوت ضد
AGENT_MIN_SL_PCT = float(os.getenv("AGENT_MIN_SL_PCT", "0.08"))
# ساعات UTC ضعيفة السيولة (ساعة بداية الشمعة). مثال: "22" أو "21,22"
AGENT_BAD_HOURS_UTC = _parse_hours(os.getenv("AGENT_BAD_HOURS_UTC", "22"))
# Aroon: المدة والمستوى (فوق/تحت 50)
AROON_PERIOD = int(os.getenv("AROON_PERIOD", "25"))
AROON_LEVEL = float(os.getenv("AROON_LEVEL", "50"))
# Money Flow Index: المدة
MFI_PERIOD = int(os.getenv("MFI_PERIOD", "14"))
# أنماط الشموع: أقل حجم للشمعة (× ATR) باش النمط يتحسب
CANDLE_MIN_RANGE_ATR = float(os.getenv("CANDLE_MIN_RANGE_ATR", "0.4"))


def _rsi(close, period: int = 14):
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.replace(0, float("nan"))
    rsi = 100 - 100 / (1 + rs)
    rsi = rsi.where(loss != 0, 100.0)
    return rsi.fillna(50)


def _atr_series(df, period: int = 14):
    high, low, close = df["high"], df["low"], df["close"]
    prev = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev).abs(), (low - prev).abs()], axis=1
    ).max(axis=1)
    return tr.rolling(period).mean()


def agent_trend(signal: str, trend):
    """وكيل الترند (M15): EMA50 ضد EMA200."""
    if not trend:
        return 0, "لا بيانات"
    aligned = (
        (signal == "buy" and trend["direction"] == "up")
        or (signal == "sell" and trend["direction"] == "down")
    )
    if aligned:
        return 1, "مع الترند"
    if trend["strong"]:
        return -1, "ضد ترند قوي"
    return 0, "ضد ترند ضعيف"


def agent_htf(signal: str, htf_df):
    """وكيل الفريم الأكبر (H1): EMA20 ضد EMA50."""
    if htf_df is None or len(htf_df) < 60:
        return 0, "لا بيانات H1"
    close = htf_df["close"]
    fast = float(close.ewm(span=20, adjust=False).mean().iloc[-1])
    slow = float(close.ewm(span=50, adjust=False).mean().iloc[-1])
    up = fast > slow
    aligned = (signal == "buy" and up) or (signal == "sell" and not up)
    if aligned:
        return 1, "H1 يدعم"
    return -1, "H1 ضد"


def agent_momentum(signal: str, df):
    """وكيل الزخم: RSI + هيستوغرام MACD."""
    if df is None or len(df) < 40:
        return 0, "لا بيانات"
    close = df["close"]
    rsi = float(_rsi(close).iloc[-1])
    macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    hist = macd - macd.ewm(span=9, adjust=False).mean()
    rising = float(hist.iloc[-1]) > float(hist.iloc[-2])
    if signal == "buy":
        if rsi < 45 and rising:
            return 1, f"RSI {rsi:.0f} وزخم يطلع"
        if rsi > 60:
            return -1, f"RSI {rsi:.0f} عالي"
        return 0, f"RSI {rsi:.0f}"
    if rsi > 55 and not rising:
        return 1, f"RSI {rsi:.0f} وزخم ينزل"
    if rsi < 40:
        return -1, f"RSI {rsi:.0f} واطي"
    return 0, f"RSI {rsi:.0f}"


def agent_volatility(df, candle_ts):
    """وكيل التقلب والجلسة: يتجنب السوق الهادئ بزاف أو العنيف أو الساعات الضعيفة."""
    if candle_ts:
        try:
            hour = int(pd.to_datetime(candle_ts).hour)
            if hour in AGENT_BAD_HOURS_UTC:
                return -1, f"ساعة ضعيفة ({hour}:00 UTC)"
        except Exception:
            pass
    if df is None or len(df) < 70:
        return 0, "لا بيانات"
    atr = _atr_series(df, 14)
    cur = atr.iloc[-1]
    avg = atr.tail(50).mean()
    if pd.isna(cur) or pd.isna(avg) or avg <= 0:
        return 0, "لا بيانات"
    ratio = float(cur / avg)
    if ratio < 0.6:
        return -1, f"سوق هادئ ({ratio:.1f}x)"
    if ratio > 2.0:
        return -1, f"تقلب عنيف ({ratio:.1f}x)"
    return 1, f"تقلب عادي ({ratio:.1f}x)"


def agent_risk(price, sl):
    """وكيل المخاطر: واش الستوب ماشي ضيق بزاف."""
    if not price or sl is None:
        return 0, "لا بيانات"
    risk_pct = abs(price - sl) / price * 100
    if risk_pct < AGENT_MIN_SL_PCT:
        return -1, f"ستوب ضيق ({risk_pct:.2f}%)"
    return 1, f"ستوب {risk_pct:.2f}%"


def agent_aroon(signal: str, df):
    """وكيل Aroon: Up/Down فوق أو تحت مستوى 50 (كيعتمد على الأعلى والأدنى فقط)."""
    period = AROON_PERIOD
    if df is None or len(df) < period + 2:
        return 0, "لا بيانات"
    high = df["high"].tail(period + 1).to_numpy()
    low = df["low"].tail(period + 1).to_numpy()
    # عدد الشموع من آخر أعلى/أدنى (آخر ظهور عند التساوي)
    since_high = int(np.argmax(high[::-1]))
    since_low = int(np.argmin(low[::-1]))
    up = 100.0 * (period - since_high) / period
    down = 100.0 * (period - since_low) / period
    note = f"Up {up:.0f} / Down {down:.0f}"
    bull = up > AROON_LEVEL and up > down
    bear = down > AROON_LEVEL and down > up
    if signal == "buy":
        if bull:
            return 1, f"{note} صاعد"
        if bear:
            return -1, f"{note} هابط"
        return 0, note
    if bear:
        return 1, f"{note} هابط"
    if bull:
        return -1, f"{note} صاعد"
    return 0, note


def agent_money_flow(signal: str, df):
    """وكيل Money Flow Index: كيحتاج حجم تداول حقيقي. إذا الحجم 0 كيمتنع (تصويت 0)."""
    period = MFI_PERIOD
    if df is None or len(df) < period + 2 or "volume" not in df.columns:
        return 0, "لا حجم"
    d = df.tail(period + 1)
    if float(d["volume"].sum()) <= 0:
        return 0, "لا حجم (المصدر ما كيعطيش)"
    tp = (d["high"] + d["low"] + d["close"]) / 3
    raw = tp * d["volume"]
    delta = tp.diff()
    pos = float(raw.where(delta > 0, 0.0).iloc[1:].sum())
    neg = float(raw.where(delta < 0, 0.0).iloc[1:].sum())
    if neg == 0:
        mfi = 100.0 if pos > 0 else 50.0
    else:
        mfi = 100 - 100 / (1 + pos / neg)
    note = f"MFI {mfi:.0f}"
    if signal == "buy":
        if mfi < 35:
            return 1, f"{note} تشبع بيعي"
        if mfi > 65:
            return -1, f"{note} عالي"
        return 0, note
    if mfi > 65:
        return 1, f"{note} تشبع شرائي"
    if mfi < 35:
        return -1, f"{note} واطي"
    return 0, note


def _candle(df, i):
    """يرجع (open, high, low, close, body, range, upper_wick, lower_wick) للشمعة i."""
    o = float(df["open"].iloc[i])
    h = float(df["high"].iloc[i])
    l = float(df["low"].iloc[i])
    c = float(df["close"].iloc[i])
    body = abs(c - o)
    rng = h - l
    upper = h - max(o, c)
    lower = min(o, c) - l
    return o, h, l, c, body, rng, upper, lower


def _detect_pattern(df):
    """يكشف أنماط الشموع على آخر الشموع المسكّرة. يرجع (اسم النمط، اتجاهه) أو (None, 0)."""
    o3, h3, l3, c3, b3, r3, up3, lo3 = _candle(df, -1)
    o2, h2, l2, c2, b2, r2, up2, lo2 = _candle(df, -2)
    o1, h1, l1, c1, b1, r1, up1, lo1 = _candle(df, -3)

    # Morning Star / Evening Star (3 شموع)
    mid1 = (o1 + c1) / 2
    if r1 > 0 and r2 > 0 and r3 > 0:
        if c1 < o1 and b1 >= 0.5 * r1 and b2 <= 0.35 * b1 and c3 > o3 and c3 > mid1:
            return "Morning Star", 1
        if c1 > o1 and b1 >= 0.5 * r1 and b2 <= 0.35 * b1 and c3 < o3 and c3 < mid1:
            return "Evening Star", -1

    # Engulfing (شمعتين)
    if c2 < o2 and c3 > o3 and o3 <= c2 and c3 >= o2 and b3 > b2:
        return "Bullish Engulfing", 1
    if c2 > o2 and c3 < o3 and o3 >= c2 and c3 <= o2 and b3 > b2:
        return "Bearish Engulfing", -1

    # Hammer / Shooting Star (شمعة وحدة)
    if r3 > 0 and b3 <= 0.4 * r3:
        if lo3 >= 2 * max(b3, 1e-9) and up3 <= 0.25 * r3:
            return "Hammer", 1
        if up3 >= 2 * max(b3, 1e-9) and lo3 <= 0.25 * r3:
            return "Shooting Star", -1

    # Doji (حيرة، بلا اتجاه)
    if r3 > 0 and b3 <= 0.1 * r3:
        return "Doji", 0

    return None, 0


def agent_candles(signal: str, df):
    """وكيل أنماط الشموع (Engulfing, Hammer, Shooting Star, Morning/Evening Star, Doji)."""
    if df is None or len(df) < 20:
        return 0, "لا بيانات"
    for col in ("open", "high", "low", "close"):
        if col not in df.columns:
            return 0, "لا بيانات"
    atr = _atr_series(df, 14).iloc[-1]
    last_range = float(df["high"].iloc[-1] - df["low"].iloc[-1])
    if pd.notna(atr) and atr > 0 and last_range < CANDLE_MIN_RANGE_ATR * float(atr):
        return 0, "شمعة صغيرة"
    name, direction = _detect_pattern(df)
    if name is None:
        return 0, "لا نمط"
    if direction == 0:
        return 0, name
    supports = (signal == "buy" and direction > 0) or (signal == "sell" and direction < 0)
    if supports:
        return 1, f"{name} يدعم"
    return -1, f"{name} ضد"


def _safe(fn, *args):
    try:
        return fn(*args)
    except Exception as e:
        return 0, f"خطأ: {e}"


def evaluate_agents(signal, df, price, sl, trend, candle_ts, htf_df=None):
    """يجمع تصويت كل الوكلاء. يرجع dict فيه score و txt و notes."""
    votes = [
        ("ترند", *_safe(agent_trend, signal, trend)),
        ("H1", *_safe(agent_htf, signal, htf_df)),
        ("زخم", *_safe(agent_momentum, signal, df)),
        ("تقلب", *_safe(agent_volatility, df, candle_ts)),
        ("مخاطر", *_safe(agent_risk, price, sl)),
        ("Aroon", *_safe(agent_aroon, signal, df)),
        ("Flow", *_safe(agent_money_flow, signal, df)),
        ("شموع", *_safe(agent_candles, signal, df)),
    ]
    score = sum(v for _, v, _ in votes)
    icons = {1: "✅", 0: "➖", -1: "❌"}
    txt = " | ".join(f"{name} {icons[v]}" for name, v, _ in votes) + f" ({score:+d})"
    notes = [f"{name}: {note}" for name, _, note in votes]
    return {"score": score, "txt": txt, "notes": notes}
