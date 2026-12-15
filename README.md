# AIxTech Crypto Trading System v184-Enhanced

> Enhanced paper-only automated cryptocurrency trading information system with advanced multi-factor adaptive strategies per asset class (incl. refined TSI & Coppock proxies, **OBV proxy**, **Williams %R**, **MFI proxy**, **EMA multi-horizon crossover**, **Stochastic RSI proxy**, **ATR proxy**, **ADX proxy**, **CCI proxy**, **ROC proxy**, **Bollinger %B**, **Keltner Channel position**, **Supertrend proxy**, **Donchian Channel position**, **Aroon oscillator proxy**, **Chaikin Money Flow proxy**, **Fisher Transform proxy**, **Hull MA proxy**, **Ultimate Oscillator proxy**, **Parabolic SAR proxy**, **Ichimoku cloud strength**, **TRIX proxy**, **Pivot Points position proxy**, enhanced volume delta & confirmation, multi-horizon elements, improved entropy anomaly, funding influence for perps), advanced anomaly detection, and strengthened zero-trust cyber and data security architecture. Research and educational purposes only. Builds on v183 and prior + agent harness patterns from zeekiankok92.

**Disclaimer:** No live order execution, no withdrawal permissions, no financial advice. Cryptocurrency trading involves substantial risk of loss. This is a paper-only information and signal system.

## Overview
Further enhancements over v183:

- Refined asset-class strategies with improved adaptive weighting based on regime, volume confirmation, and new volatility/trend strength proxies
- Added Parabolic SAR proxy for trailing stop-like trend direction, Ichimoku strength for cloud position & conversion/base line confluence, TRIX proxy for triple-smoothed momentum, and Pivot Points position for classic support/resistance context
- Stronger volume delta confirmation, multi-horizon elements, funding rate influence (for perps), and regime-adaptive thresholds in scoring and anomaly gates
- Enhanced multi-horizon elements and regime detection with ADX, CCI, Supertrend, Ultimate Oscillator, SAR, Ichimoku, and new indicators influence
- Advanced risk gates with expanded anomaly vetoes (BB extremes, Keltner extremes, Supertrend conflicts, Donchian extremes, Aroon extremes, CMF extremes, Fisher extremes, HMA divergence, Ultimate Oscillator extremes, CCI extremes, ROC spikes, StochRSI extremes, ATR spikes, ADX weakness, MFI extremes, EMA divergence-like, OBV divergence-like, Williams extremes, SAR flips, Ichimoku cloud breaks, TRIX extremes, Pivot extremes, entropy, TSI/Coppock)
- Strengthened zero-trust security: further expanded secret redaction (additional AI keys, exchanges, hardware wallets, more chain seeds, api secrets, wallet variants), improved HMAC-signed Merkle audit logs with key rotation stub, sequence integrity, basic circuit breaker with half-open logic, and enhanced OHLC input validation (including jump checks)
- Support for asset classes: major, mid_alt, small_alt, large_alt, defi, stable, high_vol, perp, yield, options_proxy, meme, layer1, layer2
- Synthetic data mode by default for CI and safe development (with optional funding proxy for perps)

## Quick Start
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
PYTHONPATH=src python -m crypto_trading demo
PYTHONPATH=src python -m crypto_trading demo --asset-class defi
PYTHONPATH=src python -m crypto_trading demo --asset-class perp
PYTHONPATH=src python -m crypto_trading demo --asset-class layer2
PYTHONPATH=src python -m crypto_trading demo --asset-class meme
```

## Architecture
See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Strategies
See [docs/trading-strategies.md](docs/trading-strategies.md).

## Security
See [SECURITY.md](SECURITY.md).

## Licence
MIT
