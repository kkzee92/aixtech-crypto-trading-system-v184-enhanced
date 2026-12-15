# Trading Strategies - v184 Enhanced

## Overview
Multi-factor adaptive strategies tailored per asset class. Combines trend, momentum, volatility, volume, and regime information into a scored signal (buy/sell/hold).

## Key Indicators
- RSI, MACD histogram, Bollinger %B, Keltner Channel position
- Stochastic, Williams %R (refined)
- ATR, ADX proxy
- Supertrend proxy, Donchian Channel position
- CCI, ROC, MFI
- Stochastic RSI
- True Strength Index (TSI) proxy (refined)
- Coppock Curve proxy for long-term momentum
- **On-Balance Volume (OBV) proxy** for volume confirmation
- **Money Flow Index (MFI) proxy** for volume-weighted momentum
- **EMA multi-horizon crossover** (short/medium/long) for trend confirmation
- **Stochastic RSI proxy** for refined momentum extremes
- **ATR proxy** for volatility measurement
- **ADX proxy** for trend strength
- **CCI proxy** for cyclical momentum
- **ROC proxy** for rate-of-change
- **Bollinger %B** for mean-reversion extremes
- **Keltner Channel position** for volatility-adjusted bands
- **Supertrend proxy** for trend direction
- **Donchian Channel position** for breakout detection
- **Aroon oscillator proxy** for trend age/strength
- **Chaikin Money Flow (CMF) proxy** for volume flow
- **Fisher Transform proxy** for normalized extremes
- **Hull Moving Average (HMA) proxy** for smooth trend slope
- **Ultimate Oscillator proxy** for multi-period momentum confluence
- **Parabolic SAR proxy** for trailing trend direction
- **Ichimoku cloud strength** for conversion/base line and cloud position
- **TRIX proxy** for triple-smoothed rate of change momentum
- **Pivot Points position proxy** for classic support/resistance context
- Multi-horizon EMAs, enhanced volume delta, liquidity proxy
- Funding rate proxy (for perps)
- Entropy proxy for anomaly detection
- Multi-window regime consensus with adaptive thresholds and volume confirmation

## Regime Classification
- trending / volatile_trending / high_vol / ranging
- Multi-window (short/medium/long) agreement for higher confidence
- Adaptive thresholds based on asset class and historical vol, influenced by ADX and CCI
- Volume confirmation and delta integrated into scoring
- Adapts thresholds and weights accordingly

## Asset-Class Specific Weighting
Weights tuned per class with refinements for new indicators (SAR, Ichimoku, TRIX, Pivot, Ultimate Oscillator, Donchian, Aroon, CMF, Fisher, HMA, BB, Keltner, Supertrend, CCI, ROC, StochRSI, ATR, ADX, MFI, EMA crossover, OBV, Williams %R, TSI, Coppock, multi-window). Higher weight on momentum for high_vol/meme, mean-reversion for stable/yield, trend for major/perp, volume confluence across classes.

## Scoring & Signals
- Composite score with tanh-normalized contributions, trend filter, volume confirmation, and multi-horizon elements
- Adaptive threshold based on volatility, regime consensus, and ADX
- Anomaly veto: extreme vol, volume spikes, residual, BB/Keltner/Donchian extremes, CCI/MFI/StochRSI/TSI/Coppock/Williams/OBV/Aroon/CMF/Fisher/HMA/Ultimate Oscillator/SAR/Ichimoku/TRIX/Pivot extremes, EMA divergence, ATR spikes, low ADX, ROC spikes, entropy shocks dampen or veto score
- Outputs structured signal dict with component values and reason

## Risk Notes
All signals are informational only. Always validate with backtesting, paper trading, and risk management. No execution logic included.
