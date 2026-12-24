# main.py
# pip install -r requirements.txt
# uvicorn main:app --reload

import asyncio
from fastapi import FastAPI, Query
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import List, Optional
import pandas as pd
import numpy as np

try:
    from tickerflow import fetch_df
except ImportError:
    fetch_df = None

app = FastAPI(title="Asku API")
app.mount("/static", StaticFiles(directory="static"), name="static")


# ============================================================
# 1. INDICATORS
# ============================================================

def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1/period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high, low, close = df["high"], df["low"], df["close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs()
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1/period, adjust=False).mean()


# ============================================================
# 2. INDICATOR VOTING
# ============================================================

def vote_ema(df: pd.DataFrame) -> int:
    if len(df) < 50:
        return 0
    e20 = ema(df["close"], 20).iloc[-1]
    e50 = ema(df["close"], 50).iloc[-1]
    return 1 if e20 > e50 else -1


def vote_rsi(df: pd.DataFrame) -> int:
    if len(df) < 20:
        return 0
    r = rsi(df["close"], 14)
    cur, prev = r.iloc[-1], r.iloc[-2]
    if pd.isna(cur) or pd.isna(prev):
        return 0
    if cur < 30 and cur > prev:
        return 1
    if cur > 70 and cur < prev:
        return -1
    if 40 <= cur <= 60:
        return 0
    return 1 if cur > 50 else -1


def vote_volume(df: pd.DataFrame) -> int:
    if len(df) < 20:
        return 0
    vol_ma = df["volume"].rolling(20).mean().iloc[-1]
    cur_vol = df["volume"].iloc[-1]
    if pd.isna(vol_ma) or cur_vol <= vol_ma * 1.5:
        return 0
    if df["close"].iloc[-1] > df["open"].iloc[-1]:
        return 1
    if df["close"].iloc[-1] < df["open"].iloc[-1]:
        return -1
    return 0


# ============================================================
# 3. TIMEFRAME ANALYSIS
# ============================================================

TIMEFRAME_WEIGHTS = {
    "1w": 2.0, "1M": 2.0,
    "1d": 2.0,
    "4h": 1.5,
    "1h": 1.0,
    "15m": 0.5,
    "5m": 0.5,
    "1m": 0.25,
}


def analyze_timeframe(df: pd.DataFrame, tf: str) -> dict:
    if df is None or len(df) < 30:
        return {
            "timeframe": tf, "signal": "NO_DATA", "strength": "NONE",
            "raw_score": 0, "weighted_score": 0, "reasons": [],
            "entry": None, "stop_loss": None, "target_1": None,
            "target_2": None, "risk_reward": None,
            "text": f"{tf}: insufficient data",
        }

    ema_v = vote_ema(df)
    rsi_v = vote_rsi(df)
    vol_v = vote_volume(df)

    reasons = []
    if ema_v == 1:
        reasons.append("EMA20 > EMA50 (trend bullish)")
    elif ema_v == -1:
        reasons.append("EMA20 < EMA50 (trend bearish)")

    r = rsi(df["close"], 14).iloc[-1]
    if rsi_v == 1 and r < 30:
        reasons.append(f"RSI {r:.1f} oversold rebound")
    elif rsi_v == -1 and r > 70:
        reasons.append(f"RSI {r:.1f} overbought pullback")
    else:
        reasons.append(f"RSI {r:.1f}")

    if vol_v != 0:
        reasons.append("volume > 1.5x average")

    raw_score = ema_v * 2 + rsi_v * 1 + vol_v * 1
    weighted = raw_score * TIMEFRAME_WEIGHTS.get(tf, 1.0)

    a = atr(df, 14).iloc[-1]
    price = df["close"].iloc[-1]
    entry = stop = t1 = t2 = rr = None
    signal = "NEUTRAL"

    if raw_score >= 3:
        signal = "LONG"
    elif raw_score <= -3:
        signal = "SHORT"

    if signal == "LONG":
        entry = round(price, 4)
        stop = round(price - 1.5 * a, 4)
        risk = entry - stop
        t1 = round(entry + 1.5 * risk, 4)
        t2 = round(entry + 2.5 * risk, 4)
        rr = 1.5
    elif signal == "SHORT":
        entry = round(price, 4)
        stop = round(price + 1.5 * a, 4)
        risk = stop - entry
        t1 = round(entry - 1.5 * risk, 4)
        t2 = round(entry - 2.5 * risk, 4)
        rr = 1.5

    strength = "HIGH" if abs(raw_score) >= 4 else ("MEDIUM" if abs(raw_score) >= 3 else "NONE")
    text = f"{tf}: {signal} ({strength}) — " + "; ".join(reasons) if reasons else f"{tf}: {signal}"

    return {
        "timeframe": tf,
        "signal": signal,
        "strength": strength,
        "raw_score": raw_score,
        "weighted_score": round(weighted, 2),
        "reasons": reasons,
        "entry": entry,
        "stop_loss": stop,
        "target_1": t1,
        "target_2": t2,
        "risk_reward": rr,
        "text": text,
    }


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
    text: str


class SignalResponse(BaseModel):
    symbol: str
    timeframes: List[TimeframeResult]
    overall: str
    overall_score: float


@app.get("/signal/{symbol}", response_model=SignalResponse)
async def get_signal(
    symbol: str,
    timeframes: str = Query(default="15m,1h,4h,1d", description="comma-separated"),
):
    tf_list = [t.strip() for t in timeframes.split(",")]
    results = []

    if fetch_df is None:
        return SignalResponse(
            symbol=symbol, timeframes=[],
            overall="tickerflow not installed", overall_score=0
        )

    for tf in tf_list:
        try:
            df = await fetch_df(symbol, tf, limit=100)
            results.append(analyze_timeframe(df, tf))
        except Exception as e:
            results.append({
                "timeframe": tf, "signal": "ERROR", "strength": "NONE",
                "raw_score": 0, "weighted_score": 0, "reasons": [],
                "entry": None, "stop_loss": None, "target_1": None,
                "target_2": None, "risk_reward": None,
                "text": f"{tf}: fetch failed — {str(e)[:60]}",
            })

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


@app.get("/")
async def root():
    return FileResponse("static/index.html")
