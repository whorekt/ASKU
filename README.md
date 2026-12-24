# Asku — Multi-Timeframe Signal Dashboard

Asku ("market" in my native language) is a signal dashboard: no charts, only indicator votes + text + risk levels.

## Run locally

    pip install -r requirements.txt
    uvicorn main:app --reload

Open http://127.0.0.1:8000

## API

    GET /signal/{symbol}?timeframes=15m,1h,4h,1d

Returns JSON with per-timeframe signal, reasons, entry/stop/targets, and overall bias.

## Architecture

- Data: tickerflow (multi-timeframe, auto provider)
- Indicators: EMA 20/50, RSI 14, Volume 20MA, ATR 14
- Signal: 3-layer filter (higher-timeframe direction, confluence score, invalidation via ATR)
- Risk: 1.5× ATR stop, 1.5R / 2.5R targets
- Aggregation: weighted by timeframe (weekly/daily 2.0, 4h 1.5, 1h 1.0, 15m 0.5)
