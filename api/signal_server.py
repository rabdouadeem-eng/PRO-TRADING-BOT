"""

import os
import time
import threading
from datetime import datetime, timezone, timedelta

import requests
import pandas as pd
from flask import Flask, jsonify, request
from flask_cors import CORS

from strategies.technical_indicators import TechnicalIndicators
from strategies.bottom_top_detector import BottomTopDetector
from ai_teacher.trading_mentor import TradingMentor
from utils.logger import setup_logger
from api.position_tracker import PositionTracker
from api.agents import evaluate_agents

logger = setup_logger("signal_server")

MEXC_KLINES_URL = "https://api.mexc.com/api/v3/klines"


def get_klines_mexc(symbol: str, interval: str = "1m", limit: int = 100):
    try:
        resp = requests.get(
            MEXC_KLINES_URL,
            params={"symbol": symbol, "interval": interval, "limit": limit},
            timeout=10,
        )
        resp.raise_for_status()
        raw = resp.json()
        if not raw:
            return None
        df = pd.DataFrame(raw, columns=[
            "timestamp", "open", "high", "low", "close", "volume",
            "close_time", "quote_volume",
        ])
        for col in ["open", "high", "low", "close", "volume"]:
            df[col] = df[col].astype(float)
        return df
    except Exception as e:
        logger.error(f"❌ خطأ فـ جلب بيانات MEXC لـ {symbol}: {e}")
        return None


TWELVEDATA_API_KEY = os.getenv("TWELVEDATA_API_KEY", "")
TWELVEDATA_URL = "https://api.twelvedata.com/time_series"

# 🔧 الفاصل الزمني للإشارات (15min باش يتوافق مع M15 اللي تراجع عليه)
SIGNAL_INTERVAL = os.getenv("SIGNAL_INTERVAL", "15min")

FOREX_SYMBOL_MAP = {
    "XAUUSD": "XAU/USD",
}
FOREX_SYMBOLS = list(FOREX_SYMBOL_MAP.keys())

# ساعات فتح وغلق السوق (UTC). فالشتاء: 22:00. فالصيف: 21:00 → بدّلهم بالـ env
FOREX_CLOSE_HOUR_UTC = int(os.getenv("FOREX_CLOSE_HOUR_UTC", "22"))
FOREX_OPEN_HOUR_UTC = int(os.getenv("FOREX_OPEN_HOUR_UTC", "22"))


def is_forex_market_open(now=None) -> bool:
    """السوق مسكّر: السبت كامل + الجمعة بعد ساعة الغلق + الأحد قبل ساعة الفتح (UTC)."""
    now = now or datetime.now(timezone.utc)
    wd, h = now.weekday(), now.hour  # Monday=0 ... Sunday=6
    if wd == 5:
        return False
    if wd == 4 and h >= FOREX_CLOSE_HOUR_UTC:
        return False
    if wd == 6 and h < FOREX_OPEN_HOUR_UTC:
        return False
    return True


# 🕐 وقت التداول: الإثنين → الجمعة بتوقيت الجزائر (UTC+1)
# المتغير TRADE_WINDOWS فـ Render، مثال: "0-2,8-17" يعني 00h-02h و 08h-17h
# القيمة الافتراضية = نفس السلوك القديم (00-03 و 05-10)
LOCAL_TZ = timezone(timedelta(hours=1))


def _parse_windows(spec: str):
    windows = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        start, end = part.split("-")
        windows.append((int(start), int(end)))
    return windows


try:
    TRADE_WINDOWS = _parse_windows(os.getenv("TRADE_WINDOWS", "0-3,5-10"))
except Exception:
    logger.error("❌ TRADE_WINDOWS غير صالح — نستعمل القيمة الافتراضية 0-3,5-10")
    TRADE_WINDOWS = [(0, 3), (5, 10)]


def is_trading_window(now=None) -> bool:
    now = now or datetime.now(LOCAL_TZ)
    if now.weekday() > 4:
        return False
    return any(start <= now.hour < end for start, end in TRADE_WINDOWS)


def _td_to_df(values):
    """يحول رد Twelve Data لـ DataFrame نظيف (بلا الشمعة اللي ما سكرتش)."""
    df = pd.DataFrame(values)
    df = df.rename(columns={"datetime": "timestamp"})
    for col in ["open", "high", "low", "close"]:
        df[col] = df[col].astype(float)
    if "volume" in df.columns:
        df["volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(0)
    else:
        df["volume"] = 0.0
    df = df.iloc[::-1].reset_index(drop=True)
    # 🔧 نحيدو آخر شمعة (ما سكرتش بعد) باش الإشارة تتبنى على شموع مسكّرة فقط
    df = df.iloc[:-1].reset_index(drop=True)
    if len(df) > 0:
        logger.info(
            f"🕒 آخر شمعة مسكّرة (UTC): {df['timestamp'].iloc[-1]} "
            f"| close={df['close'].iloc[-1]}"
        )
    return df


def get_klines_forex(symbol: str, interval: str = None, limit: int = 300):
    interval = interval or SIGNAL_INTERVAL
    if not TWELVEDATA_API_KEY:
        logger.warning("⚠️ TWELVEDATA_API_KEY غير موجود — الفوركس معطل")
        return None
    td_symbol = FOREX_SYMBOL_MAP.get(symbol)
    if not td_symbol:
        return None
    try:
        resp = requests.get(
            TWELVEDATA_URL,
            params={
                "symbol": td_symbol,
                "interval": interval,
                "outputsize": limit,
                "timezone": "UTC",
                "apikey": TWELVEDATA_API_KEY,
            },
            timeout=10,
        )
        resp.raise_for_status()
        raw = resp.json()
        values = raw.get("values")
        if not values:
            logger.error(f"❌ رد Twelve Data بلا بيانات لـ {symbol}: {raw}")
            return None
        return _td_to_df(values)
    except Exception as e:
        logger.error(f"❌ خطأ فـ جلب بيانات Twelve Data لـ {symbol}: {e}")
        return None


def get_all_forex_klines_batch(interval: str = None, limit: int = 300) -> dict:
    """يرجع dict: {symbol_internal: DataFrame}."""
    interval = interval or SIGNAL_INTERVAL
    result = {}
    if not TWELVEDATA_API_KEY:
        logger.warning("⚠️ TWELVEDATA_API_KEY غير موجود — الفوركس معطل")
        return result

    td_symbols_str = ",".join(FOREX_SYMBOL_MAP.values())
    reverse_map = {v: k for k, v in FOREX_SYMBOL_MAP.items()}

    try:
        resp = requests.get(
            TWELVEDATA_URL,
            params={
                "symbol": td_symbols_str,
                "interval": interval,
                "outputsize": limit,
                "timezone": "UTC",
                "apikey": TWELVEDATA_API_KEY,
            },
            timeout=15,
        )
        resp.raise_for_status()
        raw = resp.json()

        if "values" in raw:
            only_symbol = list(FOREX_SYMBOL_MAP.values())[0]
            items = {only_symbol: raw}
        else:
            items = raw

        for td_symbol, payload in items.items():
            internal_symbol = reverse_map.get(td_symbol)
            if not internal_symbol:
                continue
            values = payload.get("values") if isinstance(payload, dict) else None
            if not values:
                logger.error(f"❌ رد Twelve Data (batch) بلا بيانات لـ {td_symbol}: {payload}")
                continue
            result[internal_symbol] = _td_to_df(values)

    except Exception as e:
        logger.error(f"❌ خطأ فـ جلب بيانات Twelve Data (batch): {e}")

    return result


app = Flask(__name__)

ALLOWED_ORIGIN = os.getenv("SANDOQ_ORIGIN", "*")
CORS(app, resources={r"/api/*": {"origins": ALLOWED_ORIGIN}})

# الكريبتو معطل افتراضياً (يخدم فـ Sandoq). باش تفعّلو: CRYPTO_ENABLED=true
CRYPTO_ENABLED = os.getenv("CRYPTO_ENABLED", "false").lower() == "true"
SUPPORTED_SYMBOLS = (
    ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "DOGEUSDT", "SHIBUSDT", "PEPEUSDT"]
    if CRYPTO_ENABLED else []
)

CONFIDENCE_THRESHOLD = float(os.getenv("SIGNAL_CONFIDENCE_THRESHOLD", "0.80"))
CACHE_TTL_SECONDS = int(os.getenv("SIGNAL_CACHE_TTL", "300"))
AI_SIGNALS_ENABLED = os.getenv("AI_SIGNALS_ENABLED", "false").lower() == "true"
# منع التكرار: مدة التبريد بين إشارتين لنفس الرمز (بالدقائق)
SIGNAL_COOLDOWN_SECONDS = int(os.getenv("SIGNAL_COOLDOWN_MINUTES", "60")) * 60

# ستوب/هدف على أساس ATR
ATR_PERIOD = int(os.getenv("ATR_PERIOD", "14"))
ATR_SL_MULT = float(os.getenv("ATR_SL_MULT", "2.0"))
ATR_TP_MULT = float(os.getenv("ATR_TP_MULT", "3.0"))

# 🧭 فلتر الترند (EMA سريع ضد EMA بطيء على M15)
# TREND_FILTER: off = مطفي | strong = يمنع الإشارات ضد ترند قوي فقط | all = يمنع أي إشارة ضد الترند
TREND_FILTER = os.getenv("TREND_FILTER", "strong").lower()
TREND_FAST_EMA = int(os.getenv("TREND_FAST_EMA", "50"))
TREND_SLOW_EMA = int(os.getenv("TREND_SLOW_EMA", "200"))
# الترند "قوي" إذا الفرق بين الـ EMA ين >= هاد العدد × ATR
TREND_STRONG_ATR_MULT = float(os.getenv("TREND_STRONG_ATR_MULT", "1.0"))

# 🗳️ وكلاء القواعد (api/agents.py)
# AGENTS_MODE: off = مطفي | log = يعرضو التصويت فقط بلا منع | on = يمنعو إذا المجموع < AGENTS_MIN_SCORE
AGENTS_MODE = os.getenv("AGENTS_MODE", "log").lower()
AGENTS_MIN_SCORE = int(os.getenv("AGENTS_MIN_SCORE", "0"))

# التداول التلقائي (Paper Trading فقط، ما ينفذش على حساب حقيقي)
AUTO_TRADE_ENABLED = os.getenv("AUTO_TRADE_ENABLED", "true").lower() == "true"
AUTO_TRADE_SL_PCT = float(os.getenv("AUTO_TRADE_SL_PCT", "1.5")) / 100
AUTO_TRADE_TP_PCT = float(os.getenv("AUTO_TRADE_TP_PCT", "3.0")) / 100
AUTO_TRADE_INTERVAL_SECONDS = int(os.getenv("AUTO_TRADE_INTERVAL_SECONDS", "60"))
AUTO_TRADE_SYMBOLS = SUPPORTED_SYMBOLS + FOREX_SYMBOLS

INITIAL_CAPITAL = float(os.getenv("INITIAL_CAPITAL", "1000"))
RISK_PER_TRADE_PCT = float(os.getenv("RISK_PER_TRADE_PCT", "1"))

indicators = TechnicalIndicators()
detector = BottomTopDetector()
mentor = TradingMentor()

_cache_lock = threading.Lock()
_signal_cache = {}

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")
TELEGRAM_WEBHOOK_SECRET = os.getenv("TELEGRAM_WEBHOOK_SECRET", "")

# آخر إشارة تبعثات لكل رمز: {symbol: {"signal": "buy"/"sell", "ts": float}}
_last_signal = {}
_signal_lock = threading.Lock()

# الإشارات لي ديجا تفتحات لها صفقة ورقية (باش ما تتعاودش)
_opened_signals = set()


def send_telegram_message(chat_id, text: str):
    if not TELEGRAM_BOT_TOKEN:
        return
    try:
        resp = requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage",
            data={"chat_id": chat_id, "text": text, "parse_mode": "HTML"},
            timeout=10,
        )
        if resp.status_code != 200:
            logger.error(
                f"❌ تيليجرام رفض الرسالة ({resp.status_code}): {resp.text[:200]}"
            )
    except Exception as e:
        logger.error(f"❌ فشل إرسال رسالة تيليجرام: {e}")


def _fmt_price(v) -> str:
    if v is None:
        return "—"
    return f"{v:.5f}" if abs(v) < 10 else f"{v:.2f}"


def send_telegram_alert(symbol: str, signal: str, confidence: float, price: float,
                        reasons: list, sl=None, tp=None, candle_ts=None,
                        trend_txt=None, agents_txt=None):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        return
    emoji = "🟢" if signal == "buy" else "🔴"
    label = "شراء" if signal == "buy" else "بيع"
    reasons_txt = "\n".join(f"• {r}" for r in reasons) if reasons else "—"
    candle_line = f"🕒 شمعة (UTC): {candle_ts}\n" if candle_ts else ""
    trend_line = f"🧭 الترند: {trend_txt}\n" if trend_txt else ""
    agents_line = f"🗳️ الوكلاء: {agents_txt}\n" if agents_txt else ""
    text = (
        f"{emoji} <b>إشارة {label} — {symbol}</b>\n"
        f"السعر: {_fmt_price(price)}\n"
        f"ستوب: {_fmt_price(sl)} | هدف: {_fmt_price(tp)}\n"
        f"الثقة: {confidence*100:.0f}%\n"
        f"{candle_line}"
        f"{trend_line}"
        f"{agents_line}"
        f"الأسباب:\n{reasons_txt}\n"
        f"⚠️ للمراقبة فقط — القرار والتنفيذ يدوي"
    )
    send_telegram_message(TELEGRAM_CHAT_ID, text)


def _market_for_symbol(symbol: str) -> str:
    return "forex" if symbol in FOREX_SYMBOLS else "crypto"


def _atr(df, period: int = 14):
    try:
        high, low, close = df["high"], df["low"], df["close"]
        prev_close = close.shift(1)
        tr = pd.concat(
            [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
            axis=1,
        ).max(axis=1)
        val = tr.rolling(period).mean().iloc[-1]
        return float(val) if pd.notna(val) else None
    except Exception:
        return None


def _levels(signal: str, price: float, atr):
    """يحسب (ستوب، هدف) على أساس ATR، وإلا بالنسبة المئوية."""
    if atr and atr > 0:
        if signal == "buy":
            return price - ATR_SL_MULT * atr, price + ATR_TP_MULT * atr
        return price + ATR_SL_MULT * atr, price - ATR_TP_MULT * atr
    if signal == "buy":
        return price * (1 - AUTO_TRADE_SL_PCT), price * (1 + AUTO_TRADE_TP_PCT)
    return price * (1 + AUTO_TRADE_SL_PCT), price * (1 - AUTO_TRADE_TP_PCT)


def _trend_info(df, atr):
    """يحسب الترند من EMA سريع/بطيء. يرجع dict أو None إذا الشموع ما كافيش."""
    try:
        close = df["close"]
        if len(close) < TREND_SLOW_EMA + 5:
            return None
        fast = float(close.ewm(span=TREND_FAST_EMA, adjust=False).mean().iloc[-1])
        slow = float(close.ewm(span=TREND_SLOW_EMA, adjust=False).mean().iloc[-1])
        gap = fast - slow
        direction = "up" if gap > 0 else "down"
        strong = bool(atr and atr > 0 and abs(gap) >= TREND_STRONG_ATR_MULT * atr)
        return {"direction": direction, "strong": strong, "gap": round(gap, 2)}
    except Exception:
        return None


def _trend_text(trend) -> str:
    if not trend:
        return ""
    name = "صاعد" if trend["direction"] == "up" else "هابط"
    power = "قوي" if trend["strong"] else "عادي"
    return f"{name} ({power})"


def _trend_blocks(signal: str, trend) -> bool:
    """واش الفلتر يمنع هاد الإشارة (ضد الترند)؟"""
    if TREND_FILTER == "off" or not trend:
        return False
    against = (
        (signal == "buy" and trend["direction"] == "down")
        or (signal == "sell" and trend["direction"] == "up")
    )
    if not against:
        return False
    if TREND_FILTER == "all":
        return True
    return trend["strong"]  # وضع strong


def _hold(symbol: str, reasons: list, confidence: float = 0.0, price=None) -> dict:
    return {
        "symbol": symbol, "signal": "hold", "confidence": round(float(confidence), 4),
        "reasons": reasons, "price": price, "atr": None, "sl": None, "tp": None,
        "notified": False,
    }


def _compute_signal(symbol: str, market: str = "crypto", df=None) -> dict:
    try:
        # 🔧 السوق مسكّر → ما نحسبوش ولا نبعثو أي إشارة
        if market == "forex" and not is_forex_market_open():
            return _hold(symbol, ["السوق مسكّر"])

        # 🔧 خارج وقت التداول (حسب TRADE_WINDOWS)
        if not is_trading_window():
            return _hold(symbol, ["خارج وقت التداول"])

        if df is None:
            if market == "forex":
                df = get_klines_forex(symbol)
            else:
                df = get_klines_mexc(symbol, interval="5m", limit=100)

        if df is None or len(df) < 30:
            return _hold(symbol, ["بيانات غير كافية"])

        # وقت آخر شمعة مسكّرة (UTC) — يتعرض فـ التنبيه باش نقارنوه مع الشارت
        candle_ts = str(df["timestamp"].iloc[-1]) if "timestamp" in df.columns else None

        # الترند يتحسب على الشموع الخام قبل المؤشرات
        raw_df = df
        trend = _trend_info(raw_df, _atr(raw_df, ATR_PERIOD))
        trend_txt = _trend_text(trend)

        df = indicators.add_all_indicators(df)
        bottom = detector.detect_bottom(df)
        top = detector.detect_top(df)
        ai_pred = mentor.predict(df)

        price = float(df["close"].iloc[-1])
        atr = _atr(df, ATR_PERIOD)

        bottom_ok = bottom["is_bottom"] and bottom["confidence"] >= CONFIDENCE_THRESHOLD
        top_ok = top["is_top"] and top["confidence"] >= CONFIDENCE_THRESHOLD

        if bottom_ok and top_ok:
            # 🔧 تناقض: قاع وقمة فنفس الوقت → ما نعطيوش إشارة
            signal, confidence, reasons = "hold", 0.0, ["تناقض بين إشارة الشراء والبيع"]
        elif bottom_ok:
            signal, confidence, reasons = "buy", bottom["confidence"], bottom["reasons"]
        elif top_ok:
            signal, confidence, reasons = "sell", top["confidence"], top["reasons"]
        elif AI_SIGNALS_ENABLED and ai_pred["confidence"] >= CONFIDENCE_THRESHOLD:
            signal, confidence, reasons = ai_pred["signal"], ai_pred["confidence"], ["تنبؤ نموذج AI"]
        else:
            signal, confidence, reasons = "hold", max(bottom["confidence"], top["confidence"]), []

        # 🧭 فلتر الترند — قبل الاستراحة، باش الإشارة الممنوعة ما تبدا حتى استراحة
        if signal in ("buy", "sell") and _trend_blocks(signal, trend):
            blocked = "شراء" if signal == "buy" else "بيع"
            logger.info(
                f"🧭 فلتر الترند منع إشارة {blocked} {symbol} @ {price} "
                f"| الترند: {trend_txt} | شمعة {candle_ts}"
            )
            signal = "hold"
            reasons = [f"فلتر الترند: منعنا إشارة {blocked} ضد ترند {trend_txt}"]

        # 🗳️ وكلاء القواعد
        levels = (None, None)
        agents_res = None
        if signal in ("buy", "sell"):
            levels = _levels(signal, price, atr)
            if AGENTS_MODE != "off":
                htf_df = None
                if market == "forex":
                    htf_df = get_klines_forex(symbol, interval="1h", limit=250)
                agents_res = evaluate_agents(
                    signal, raw_df, price, levels[0], trend, candle_ts, htf_df
                )
                logger.info(
                    f"🗳️ الوكلاء {symbol} {signal}: {agents_res['txt']} "
                    f"| {' ; '.join(agents_res['notes'])}"
                )
                if AGENTS_MODE == "on" and agents_res["score"] < AGENTS_MIN_SCORE:
                    blocked = "شراء" if signal == "buy" else "بيع"
                    logger.info(f"🗳️ الوكلاء منعو إشارة {blocked} {symbol} (مجموع {agents_res['score']})")
                    signal = "hold"
                    reasons = [f"الوكلاء منعو إشارة {blocked}: {agents_res['txt']}"]
                    levels = (None, None)

        notify = False
        if signal in ("buy", "sell"):
            now = time.time()
            with _signal_lock:
                last = _last_signal.get(symbol)
                if last and (now - last["ts"]) < SIGNAL_COOLDOWN_SECONDS:
                    if last["signal"] != signal:
                        # 🔧 إشارة عكسية خلال فترة التبريد → نتجاهلوها
                        signal = "hold"
                        reasons = ["إشارة عكسية خلال فترة التبريد — متجاهلة"]
                    # نفس الاتجاه خلال التبريد → نخليها بلا تنبيه جديد
                else:
                    _last_signal[symbol] = {"signal": signal, "ts": now}
                    notify = True

        sl, tp = levels if signal in ("buy", "sell") else (None, None)

        if notify:
            send_telegram_alert(
                symbol, signal, confidence, price, reasons,
                sl=sl, tp=tp, candle_ts=candle_ts, trend_txt=trend_txt,
                agents_txt=agents_res["txt"] if agents_res else None,
            )

        return {
            "symbol": symbol, "signal": signal,
            "confidence": round(float(confidence), 4),
            "reasons": reasons, "price": price,
            "atr": atr, "sl": sl, "tp": tp,
            "candle_ts": candle_ts,
            "trend": trend,
            "agents": agents_res,
            "notified": notify,
        }
    except Exception as e:
        logger.error(f"❌ خطأ فـ حساب الإشارة لـ {symbol}: {e}")
        return _hold(symbol, [f"error: {e}"])


def _get_cached_or_compute(symbol: str, market: str = None) -> dict:
    market = market or _market_for_symbol(symbol)
    cache_key = f"{market}:{symbol}"
    now = time.time()
    with _cache_lock:
        cached = _signal_cache.get(cache_key)
        if cached and (now - cached["ts"]) < CACHE_TTL_SECONDS:
            return cached["data"]

    data = _compute_signal(symbol, market=market)
    with _cache_lock:
        _signal_cache[cache_key] = {"data": data, "ts": now}
    return data


def _get_or_compute_all_forex_batch() -> list:
    """يجيب كل الأزواج بطلب HTTP واحد (batch). برا وقت التداول ما كاين حتى طلب."""
    now = time.time()
    cached_results = {}
    missing = []

    with _cache_lock:
        for s in FOREX_SYMBOLS:
            cached = _signal_cache.get(f"forex:{s}")
            if cached and (now - cached["ts"]) < CACHE_TTL_SECONDS:
                cached_results[s] = cached["data"]
            else:
                missing.append(s)

    if missing:
        if is_forex_market_open() and is_trading_window():
            batch_data = get_all_forex_klines_batch()
        else:
            batch_data = {}
        for s in missing:
            data = _compute_signal(s, market="forex", df=batch_data.get(s))
            with _cache_lock:
                _signal_cache[f"forex:{s}"] = {"data": data, "ts": time.time()}
            cached_results[s] = data

    return [cached_results[s] for s in FOREX_SYMBOLS]


tracker = PositionTracker(get_signal_func=_get_cached_or_compute)
tracker.start_background_checker()


def _auto_trade_loop():
    logger.info(
        f"🤖 الفتح التلقائي (Paper) — عتبة الثقة: {CONFIDENCE_THRESHOLD} "
        f"| ATR SL x{ATR_SL_MULT} / TP x{ATR_TP_MULT} | نوافذ: {TRADE_WINDOWS} "
        f"| استراحة: {SIGNAL_COOLDOWN_SECONDS // 60} د "
        f"| فلتر الترند: {TREND_FILTER} (EMA{TREND_FAST_EMA}/{TREND_SLOW_EMA}) "
        f"| وكلاء: {AGENTS_MODE} (حد أدنى {AGENTS_MIN_SCORE})"
    )
    while True:
        try:
            forex_signals = {s["symbol"]: s for s in _get_or_compute_all_forex_batch()}

            for symbol in AUTO_TRADE_SYMBOLS:
                market = _market_for_symbol(symbol)
                if market == "forex":
                    sig = forex_signals.get(symbol)
                    if sig is None:
                        continue
                else:
                    sig = _get_cached_or_compute(symbol, market=market)

                if sig["signal"] not in ("buy", "sell"):
                    continue
                if sig["confidence"] < CONFIDENCE_THRESHOLD:
                    continue
                if sig["price"] is None or sig.get("sl") is None or sig.get("tp") is None:
                    continue

                # 🔧 صفقة ورقية غير للإشارة لي انبعثات فعلا فتيليغرام، ومرة وحدة
                if not sig.get("notified"):
                    continue
                signal_key = f"{symbol}:{sig.get('candle_ts')}:{sig['signal']}"
                if signal_key in _opened_signals:
                    continue
                _opened_signals.add(signal_key)
                if len(_opened_signals) > 500:
                    _opened_signals.clear()

                price = sig["price"]
                direction = sig["signal"]
                sl, tp = sig["sl"], sig["tp"]
                reason = " + ".join(sig.get("reasons", [])) or "تداول تلقائي"

                result = tracker.open_trade(
                    symbol=symbol,
                    direction=direction,
                    price=price,
                    sl=sl,
                    tp=tp,
                    market=market,
                    reason=reason,
                )
                if result.get("error") == "duplicate_position":
                    continue
                logger.info(
                    f"🟢 صفقة Paper {direction} {symbol} @ {price} "
                    f"(ثقة {sig['confidence']}) SL:{round(sl, 4)} TP:{round(tp, 4)}"
                )
        except Exception as e:
            logger.error(f"❌ خطأ فـ الفتح التلقائي: {e}")
        time.sleep(AUTO_TRADE_INTERVAL_SECONDS)


if AUTO_TRADE_ENABLED:
    threading.Thread(target=_auto_trade_loop, daemon=True).start()
else:
    logger.info("⏸️ الفتح التلقائي معطل (AUTO_TRADE_ENABLED=false)")


@app.route("/api/signal/<symbol>", methods=["GET"])
def get_signal(symbol):
    symbol = symbol.upper()
    if symbol not in SUPPORTED_SYMBOLS:
        return jsonify({"error": f"symbol {symbol} not supported"}), 400
    return jsonify(_get_cached_or_compute(symbol, market="crypto"))


@app.route("/api/signals", methods=["GET"])
def get_all_signals():
    results = [_get_cached_or_compute(s, market="crypto") for s in SUPPORTED_SYMBOLS]
    return jsonify({"threshold": CONFIDENCE_THRESHOLD, "signals": results, "ts": time.time()})


@app.route("/api/forex-signal/<symbol>", methods=["GET"])
def get_forex_signal(symbol):
    symbol = symbol.upper()
    if symbol not in FOREX_SYMBOLS:
        return jsonify({"error": f"symbol {symbol} not supported"}), 400
    return jsonify(_get_cached_or_compute(symbol, market="forex"))


@app.route("/api/forex-signals", methods=["GET"])
def get_all_forex_signals():
    results = _get_or_compute_all_forex_batch()
    return jsonify({
        "threshold": CONFIDENCE_THRESHOLD,
        "market_open": is_forex_market_open(),
        "trading_window": is_trading_window(),
        "signals": results,
        "ts": time.time(),
    })


@app.route("/api/trade/open", methods=["POST"])
def open_trade():
    data = request.get_json(force=True)
    result = tracker.open_trade(
        symbol=data["symbol"],
        direction=data["direction"],
        price=float(data["price"]),
        sl=float(data["sl"]),
        tp=float(data["tp"]),
        market=data.get("market", "forex"),
        reason=data.get("reason", ""),
    )
    return jsonify(result)


@app.route("/api/trade/close/<int:trade_id>", methods=["POST"])
def close_trade(trade_id):
    result = tracker.close_trade(trade_id)
    if result is None:
        return jsonify({"error": "trade not found or already closed"}), 404
    return jsonify(result)


@app.route("/api/trades", methods=["GET"])
def get_trades():
    return jsonify(tracker.get_all_trades())


@app.route("/api/trade-stats", methods=["GET"])
def get_trade_stats():
    return jsonify(tracker.get_stats())


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "auto_trade": AUTO_TRADE_ENABLED,
        "crypto_enabled": CRYPTO_ENABLED,
        "market_open": is_forex_market_open(),
        "trading_window": is_trading_window(),
        "interval": SIGNAL_INTERVAL,
        "cooldown_minutes": SIGNAL_COOLDOWN_SECONDS // 60,
        "trend_filter": TREND_FILTER,
        "agents_mode": AGENTS_MODE,
        "trade_windows": TRADE_WINDOWS,
    })
