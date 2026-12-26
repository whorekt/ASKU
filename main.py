# main.py
# pip install -r requirements.txt
# uvicorn main:app --reload

import os
from fastapi import FastAPI, Query
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
from typing import List, Optional
import pandas as pd
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")

app = FastAPI(title="Asku API")
if os.path.isdir(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def get_fetcher():
    try:
        from tickerflow import fetch_df
        return fetch_df
    except Exception as e:
        print(f"tickerflow import failed: {e}")
        return None


# ============================================================
# 1. INDICATORS
# ============================================================

def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def stoch_rsi(series: pd.Series, rsi_period: int = 14, stoch_period: int = 14, smooth_k: int = 3, smooth_d: int = 3):
    """Stochastic RSI returning (%K, %D)."""
    r = rsi(series, rsi_period)
    min_r = r.rolling(stoch_period).min()
    max_r = r.rolling(stoch_period).max()
    denom = (max_r - min_r).replace(0, np.nan)
    raw_k = 100 * (r - min_r) / denom
    k = raw_k.rolling(smooth_k).mean()
    d = k.rolling(smooth_d).mean()
    return k, d


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high, low, close = df["high"], df["low"], df["close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs()
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False).mean()


# ============================================================
# 2. STRUCTURE, S/R, CANDLES
# ============================================================

def find_swing_levels(df: pd.DataFrame, lookback: int = 5) -> dict:
    highs = df["high"].values
    lows = df["low"].values
    n = len(df)
    swing_highs, swing_lows = [], []

    for i in range(lookback, n - lookback):
        if highs[i] == max(highs[i - lookback:i + lookback + 1]):
            swing_highs.append(round(float(highs[i]), 4))
        if lows[i] == min(lows[i - lookback:i + lookback + 1]):
            swing_lows.append(round(float(lows[i]), 4))

    price = float(df["close"].iloc[-1])
    res_above = [h for h in swing_highs if h > price]
    sup_below = [l for l in swing_lows if l < price]

    return {
        "nearest_resistance": min(res_above) if res_above else None,
        "nearest_support": max(sup_below) if sup_below else None,
    }


def detect_candle_pattern(df: pd.DataFrame) -> dict:
    if len(df) < 2:
        return {"bullish": False, "bearish": False, "note": ""}

    o, h, l, c = [float(df[x].iloc[-1]) for x in ("open", "high", "low", "close")]
    po, ph, pl, pc = [float(df[x].iloc[-2]) for x in ("open", "high", "low", "close")]

    body = abs(c - o)
    upper_wick = h - max(o, c)
    lower_wick = min(o, c) - l
    rng = h - l if h != l else 1e-9

    if lower_wick > 2 * body and lower_wick > 0.5 * rng:
        return {"bullish": True, "bearish": False, "note": "Bullish rejection wick"}
    if upper_wick > 2 * body and upper_wick > 0.5 * rng:
        return {"bullish": False, "bearish": True, "note": "Bearish rejection wick"}
    if c > o and pc < po and c >= po and o <= pc:
        return {"bullish": True, "bearish": False, "note": "Bullish engulfing candle"}
    if c < o and pc > po and c <= po and o >= pc:
        return {"bullish": False, "bearish": True, "note": "Bearish engulfing candle"}
    if c > o and body >= 0.6 * rng and c > ph:
        return {"bullish": True, "bearish": False, "note": "Strong bullish close above previous high"}
    if c < o and body >= 0.6 * rng and c < pl:
        return {"bullish": False, "bearish": True, "note": "Strong bearish close below previous low"}

    return {"bullish": False, "bearish": False, "note": ""}


def candle_structure(df: pd.DataFrame) -> str:
    if len(df) < 30:
        return "unknown"
    recent_high = df["high"].iloc[-10:].max()
    prev_high = df["high"].iloc[-20:-10].max()
    recent_low = df["low"].iloc[-10:].min()
    prev_low = df["low"].iloc[-20:-10].min()

    if recent_high > prev_high and recent_low > prev_low:
        return "bullish_structure (HH/HL)"
    if recent_high < prev_high and recent_low < prev_low:
        return "bearish_structure (LH/LL)"
    return "ranging"


# ============================================================
# 3. WEIGHTED CONFLUENCE ENGINE (0–11, threshold 7)
# ============================================================

TIMEFRAME_WEIGHTS = {
    "1M": 2.0, "1w": 2.0, "3d": 1.75, "1d": 2.0,
    "12h": 1.5, "6h": 1.5, "4h": 1.5, "2h": 1.25,
    "1h": 1.0, "30m": 0.75, "15m": 0.5, "5m": 0.5,
    "3m": 0.35, "1m": 0.25,
}

HTF_GATE = {
    "1M": "1w", "1w": "1M", "1d": "1w", "4h": "1d",
    "1h": "4h", "15m": "1h", "5m": "15m", "1m": "5m",
}

CONFLUENCE_THRESHOLD = 7  # now out of 11


def empty_result(tf: str, signal: str, text: str) -> dict:
    return {
        "timeframe": tf, "signal": signal, "strength": "NONE",
        "raw_score": 0, "weighted_score": 0.0, "reasons": [],
        "entry": None, "stop_loss": None, "target_1": None,
        "target_2": None, "risk_reward": None,
        "price": None, "change_pct": None,
        "support": None, "resistance": None,
        "candle_note": "", "context": "trend", "text": text,
    }


def analyze_timeframe(df: pd.DataFrame, tf: str) -> dict:
    if df is None or len(df) < 50:
        return empty_result(tf, "NO_DATA", f"{tf}: insufficient data")

    try:
        df = df.rename(columns={c: str(c).lower() for c in df.columns})
        if not {"open", "high", "low", "close", "volume"}.issubset(df.columns):
            return empty_result(tf, "ERROR", f"{tf}: missing OHLCV columns")

        close = df["close"]
        price = float(close.iloc[-1])
        prev_price = float(close.iloc[-2])
        change_pct = ((price - prev_price) / prev_price) * 100 if prev_price else 0

        e20_s = ema(close, 20)
        e50_s = ema(close, 50)
        e20 = float(e20_s.iloc[-1])
        e50 = float(e50_s.iloc[-1])
        e50_prev = float(e50_s.iloc[-6]) if len(e50_s) >= 6 else e50

        rsi_s = rsi(close, 14)
        r = float(rsi_s.iloc[-1]) if not pd.isna(rsi_s.iloc[-1]) else 50.0

        # Stochastic RSI
        k_s, d_s = stoch_rsi(close)
        stoch_k = float(k_s.iloc[-1]) if not pd.isna(k_s.iloc[-1]) else 50.0
        stoch_d = float(d_s.iloc[-1]) if not pd.isna(d_s.iloc[-1]) else 50.0
        stoch_k_prev = float(k_s.iloc[-2]) if len(k_s) >= 2 and not pd.isna(k_s.iloc[-2]) else stoch_k

        a_s = atr(df, 14)
        a = float(a_s.iloc[-1]) if not pd.isna(a_s.iloc[-1]) else price * 0.01
        if a <= 0:
            a = price * 0.01

        vol_ma = float(df["volume"].rolling(20).mean().iloc[-1]) if len(df) >= 20 else 0
        cur_vol = float(df["volume"].iloc[-1])
        vol_surge = vol_ma > 0 and cur_vol > 1.5 * vol_ma

        sr = find_swing_levels(df)
        nearest_sup = sr["nearest_support"]
        nearest_res = sr["nearest_resistance"]

        candle = detect_candle_pattern(df)
        struct = candle_structure(df)

        atr_pct = (a / price) * 100
        atr_ma_series = a_s.rolling(20).mean()
        atr_ma = float(atr_ma_series.iloc[-1]) if len(atr_ma_series) >= 20 and not pd.isna(atr_ma_series.iloc[-1]) else a

        base_reasons = []
        base_reasons.append("EMA20 > EMA50" if e20 > e50 else "EMA20 < EMA50")
        base_reasons.append(f"RSI {r:.1f}")
        base_reasons.append(f"StochRSI K {stoch_k:.1f} / D {stoch_d:.1f}")
        base_reasons.append(struct)
        if candle["note"]:
            base_reasons.append(candle["note"])
        if nearest_res:
            base_reasons.append(f"Resistance {nearest_res} (+{((nearest_res - price) / price) * 100:.2f}%)")
        if nearest_sup:
            base_reasons.append(f"Support {nearest_sup} (-{((price - nearest_sup) / price) * 100:.2f}%)")

        if atr_pct < 0.2:
            return {
                **empty_result(tf, "WAIT", f"{tf}: WAIT — dead market (ATR < 0.2%)"),
                "reasons": base_reasons + ["⚠ Volatility too low"],
                "price": round(price, 4), "change_pct": round(change_pct, 2),
                "support": nearest_sup, "resistance": nearest_res,
            }
        if atr_ma > 0 and a > 3 * atr_ma:
            return {
                **empty_result(tf, "WAIT", f"{tf}: WAIT — volatility spike (news chaos)"),
                "reasons": base_reasons + ["⚠ ATR > 3× average"],
                "price": round(price, 4), "change_pct": round(change_pct, 2),
                "support": nearest_sup, "resistance": nearest_res,
            }

        risk_dist = min(1.5 * a, price * 0.05)

        near_support = nearest_sup is not None and ((price - nearest_sup) / price) <= 0.015
        breaking_out = nearest_res is not None and price > nearest_res
        res_too_close = nearest_res is not None and ((nearest_res - price) / price) < 0.012 and not breaking_out

        near_resistance = nearest_res is not None and ((nearest_res - price) / price) <= 0.015
        breaking_down = nearest_sup is not None and price < nearest_sup
        sup_too_close = nearest_sup is not None and ((price - nearest_sup) / price) < 0.012 and not breaking_down

        # ---------- LONG confluence (0–11) ----------
        long_score = 0
        long_layers = []

        ema_slope_up = e50 > e50_prev
        if e20 > e50 and ema_slope_up:
            long_score += 2; long_layers.append("EMA trend + slope up (+2)")
        if 45 <= r <= 65:
            long_score += 1; long_layers.append("RSI 45–65 (+1)")
        # Stochastic RSI bullish: K > D and K rising from oversold zone
        if stoch_k > stoch_d and stoch_k < 80 and stoch_k > stoch_k_prev:
            long_score += 1; long_layers.append("StochRSI bullish cross (+1)")
        if struct.startswith("bullish"):
            long_score += 1; long_layers.append("bullish structure (+1)")
        if candle["bullish"]:
            long_score += 1; long_layers.append("bullish candle (+1)")
        if vol_surge:
            long_score += 1; long_layers.append("volume > 1.5× (+1)")

        # near support/breakout — blocked by bearish candle or resistance too close
        if (near_support or breaking_out) and not candle["bearish"] and not res_too_close:
            long_score += 2; long_layers.append("near support/breakout (+2)")

        if nearest_res is None or breaking_out:
            long_score += 1; long_layers.append("open room to target (+1)")
        else:
            est_stop = nearest_sup * 0.997 if near_support and nearest_sup else price - risk_dist
            est_risk = max(price - est_stop, 1e-9)
            if (nearest_res - price) >= 1.5 * est_risk:
                long_score += 1; long_layers.append("room ≥ 1.5R (+1)")

        # ---------- SHORT confluence (0–11) ----------
        short_score = 0
        short_layers = []

        ema_slope_dn = e50 < e50_prev
        if e20 < e50 and ema_slope_dn:
            short_score += 2; short_layers.append("EMA trend + slope down (+2)")
        if 35 <= r <= 55:
            short_score += 1; short_layers.append("RSI 35–55 (+1)")
        # Stochastic RSI bearish: K < D and K falling from overbought zone
        if stoch_k < stoch_d and stoch_k > 20 and stoch_k < stoch_k_prev:
            short_score += 1; short_layers.append("StochRSI bearish cross (+1)")
        if struct.startswith("bearish"):
            short_score += 1; short_layers.append("bearish structure (+1)")
        if candle["bearish"]:
            short_score += 1; short_layers.append("bearish candle (+1)")
        if vol_surge:
            short_score += 1; short_layers.append("volume > 1.5× (+1)")

        if (near_resistance or breaking_down) and not candle["bullish"] and not sup_too_close:
            short_score += 2; short_layers.append("near resistance/breakdown (+2)")

        if nearest_sup is None or breaking_down:
            short_score += 1; short_layers.append("open room to target (+1)")
        else:
            est_stop_s = nearest_res * 1.003 if near_resistance and nearest_res else price + risk_dist
            est_risk_s = max(est_stop_s - price, 1e-9)
            if (price - nearest_sup) >= 1.5 * est_risk_s:
                short_score += 1; short_layers.append("room ≥ 1.5R (+1)")

        # ---------- Decide ----------
        # Hard block: resistance too close → LONG not allowed (unless breaking out)
        if res_too_close and long_score >= CONFLUENCE_THRESHOLD and long_score > short_score:
            return {
                **empty_result(tf, "WAIT",
                    f"{tf}: WAIT — resistance {nearest_res} only +{((nearest_res - price) / price) * 100:.2f}% away"),
                "reasons": base_reasons + [
                    f"⚠ Resistance {nearest_res} only +{((nearest_res - price) / price) * 100:.2f}% away — wait for pullback to support or breakout above resistance"
                ],
                "price": round(price, 4), "change_pct": round(change_pct, 2),
                "support": nearest_sup, "resistance": nearest_res,
            }

        # Hard block: support too close → SHORT not allowed (unless breaking down)
        if sup_too_close and short_score >= CONFLUENCE_THRESHOLD and short_score > long_score:
            return {
                **empty_result(tf, "WAIT",
                    f"{tf}: WAIT — support {nearest_sup} only -{((price - nearest_sup) / price) * 100:.2f}% away"),
                "reasons": base_reasons + [
                    f"⚠ Support {nearest_sup} only -{((price - nearest_sup) / price) * 100:.2f}% away — wait for bounce or breakdown below support"
                ],
                "price": round(price, 4), "change_pct": round(change_pct, 2),
                "support": nearest_sup, "resistance": nearest_res,
            }

        if long_score >= CONFLUENCE_THRESHOLD and long_score > short_score:
            # Entry at structure: support if near_support, else current price (breakout)
            entry = round(nearest_sup, 4) if near_support and nearest_sup and not breaking_out else round(price, 4)
            stop = round(nearest_sup * 0.997, 4) if near_support and nearest_sup else round(entry - risk_dist, 4)
            if stop >= entry:
                stop = round(entry - risk_dist, 4)
            risk = entry - stop
            if nearest_res and nearest_res > entry and (nearest_res - entry) >= 1.5 * risk:
                t1 = round(nearest_res, 4)
                t2 = round(nearest_res + 1.5 * risk, 4)
            else:
                t1 = round(entry + 1.5 * risk, 4)
                t2 = round(entry + 2.5 * risk, 4)
            rr = round((t1 - entry) / risk, 2) if risk > 0 else None
            strength = "HIGH" if long_score >= 9 else "MEDIUM"
            raw_score = long_score - 3
            weighted = raw_score * TIMEFRAME_WEIGHTS.get(tf, 1.0)
            return {
                "timeframe": tf, "signal": "LONG", "strength": strength,
                "raw_score": raw_score, "weighted_score": round(weighted, 2),
                "reasons": base_reasons + [f"Confluence {long_score}/11"] + long_layers,
                "entry": entry, "stop_loss": stop, "target_1": t1, "target_2": t2,
                "risk_reward": rr, "price": round(price, 4),
                "change_pct": round(change_pct, 2),
                "support": nearest_sup, "resistance": nearest_res,
                "candle_note": candle["note"], "context": "trend",
                "text": f"{tf}: LONG ({strength}) — confluence {long_score}/11",
            }

        if short_score >= CONFLUENCE_THRESHOLD and short_score > long_score:
            entry = round(nearest_res, 4) if near_resistance and nearest_res and not breaking_down else round(price, 4)
            stop = round(nearest_res * 1.003, 4) if near_resistance and nearest_res else round(entry + risk_dist, 4)
            if stop <= entry:
                stop = round(entry + risk_dist, 4)
            risk = stop - entry
            if nearest_sup and nearest_sup < entry and (entry - nearest_sup) >= 1.5 * risk:
                t1 = round(nearest_sup, 4)
                t2 = round(max(nearest_sup - 1.5 * risk, 0), 4)
            else:
                t1 = round(max(entry - 1.5 * risk, 0), 4)
                t2 = round(max(entry - 2.5 * risk, 0), 4)
            rr = round((entry - t1) / risk, 2) if risk > 0 else None
            strength = "HIGH" if short_score >= 9 else "MEDIUM"
            raw_score = -(short_score - 3)
            weighted = raw_score * TIMEFRAME_WEIGHTS.get(tf, 1.0)
            return {
                "timeframe": tf, "signal": "SHORT", "strength": strength,
                "raw_score": raw_score, "weighted_score": round(weighted, 2),
                "reasons": base_reasons + [f"Confluence {short_score}/11"] + short_layers,
                "entry": entry, "stop_loss": stop, "target_1": t1, "target_2": t2,
                "risk_reward": rr, "price": round(price, 4),
                "change_pct": round(change_pct, 2),
                "support": nearest_sup, "resistance": nearest_res,
                "candle_note": candle["note"], "context": "trend",
                "text": f"{tf}: SHORT ({strength}) — confluence {short_score}/11",
            }

        best = max(long_score, short_score)
        return {
            **empty_result(tf, "WAIT", f"{tf}: WAIT — confluence {best}/11 (need {CONFLUENCE_THRESHOLD})"),
            "reasons": base_reasons + [
                f"Confluence: LONG {long_score}/11, SHORT {short_score}/11 (need {CONFLUENCE_THRESHOLD})"
            ],
            "price": round(price, 4),
            "change_pct": round(change_pct, 2),
            "support": nearest_sup, "resistance": nearest_res,
        }

    except Exception as e:
        return empty_result(tf, "ERROR", f"{tf}: analyze failed — {str(e)[:80]}")


# ============================================================
# 4. RESPONSE MODELS
# ============================================================

class TimeframeResult(BaseModel):
    timeframe: str
    signal: str
    strength: Optional[str] = None
    raw_score: Optional[int] = None
    weighted_score: Optional[float] = None
    reasons: List[str] = []
    entry: Optional[float] = None
    stop_loss: Optional[float] = None
    target_1: Optional[float] = None
    target_2: Optional[float] = None
    risk_reward: Optional[float] = None
    price: Optional[float] = None
    change_pct: Optional[float] = None
    support: Optional[float] = None
    resistance: Optional[float] = None
    candle_note: Optional[str] = ""
    context: Optional[str] = "trend"
    text: str


class SignalResponse(BaseModel):
    symbol: str
    timeframes: List[TimeframeResult]
    overall: str
    overall_score: float


# ============================================================
# 5. ROUTES
# ============================================================

@app.get("/signal/{symbol}", response_model=SignalResponse)
async def get_signal(
    symbol: str,
    timeframes: str = Query(default="15m,1h,4h,1d"),
):
    tf_list = [t.strip() for t in timeframes.split(",")]
    results = []

    fetch_df = get_fetcher()
    if fetch_df is None:
        return SignalResponse(
            symbol=symbol, timeframes=[],
            overall="tickerflow not installed", overall_score=0
        )

    for tf in tf_list:
        try:
            df = await fetch_df(symbol, tf, limit=120)
            results.append(analyze_timeframe(df, tf))
        except Exception as e:
            results.append(empty_result(tf, "ERROR", f"{tf}: fetch failed — {str(e)[:80]}"))

    sig_map = {r["timeframe"]: r["signal"] for r in results}
    for r in results:
        tf = r["timeframe"]
        htf = HTF_GATE.get(tf)
        if htf and htf in sig_map and r["signal"] in ("LONG", "SHORT"):
            htf_sig = sig_map[htf]
            if htf_sig == "SHORT" and r["signal"] == "LONG":
                r["context"] = "counter-trend bounce"
                r["reasons"].append(f"⚠ Counter-trend bounce: {htf} bearish")
                r["weighted_score"] = round(r["weighted_score"] * 0.25, 2)
            elif htf_sig == "LONG" and r["signal"] == "SHORT":
                r["context"] = "counter-trend pullback"
                r["reasons"].append(f"⚠ Counter-trend pullback: {htf} bullish")
                r["weighted_score"] = round(r["weighted_score"] * 0.25, 2)

    total = sum(r.get("weighted_score", 0) for r in results)

    if total >= 10:
        overall = f"Strong long bias ({total:+.1f})"
    elif total >= 4:
        overall = f"Moderate long bias ({total:+.1f})"
    elif total <= -10:
        overall = f"Strong short bias ({total:+.1f})"
    elif total <= -4:
        overall = f"Moderate short bias ({total:+.1f})"
    else:
        overall = f"No clear bias ({total:+.1f}) — wait and see"

    return SignalResponse(
        symbol=symbol,
        timeframes=results,
        overall=overall,
        overall_score=round(total, 2),
    )


@app.get("/health")
async def health():
    return {"status": "ok", "tickerflow_installed": get_fetcher() is not None}


@app.get("/")
async def root():
    index = os.path.join(STATIC_DIR, "index.html")
    if os.path.isfile(index):
        return FileResponse(index)
    return JSONResponse(status_code=500, content={"error": "index.html missing"})