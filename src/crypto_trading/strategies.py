"""Multi-factor adaptive strategies per asset class (enhanced v184)."""
import pandas as pd
import numpy as np
from typing import List, Dict, Any

def _rsi(close: pd.Series, period: int = 14) -> float:
    delta = close.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / (loss + 1e-8)
    rsi = 100 - (100 / (1 + rs))
    return float(rsi.iloc[-1]) if not pd.isna(rsi.iloc[-1]) else 50.0

def _macd_hist(close: pd.Series) -> float:
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    return float((macd - signal).iloc[-1]) if not pd.isna((macd - signal).iloc[-1]) else 0.0

def _tsi_proxy(close: pd.Series, r: int = 25, s: int = 13) -> float:
    diff = close.diff()
    abs_diff = diff.abs()
    ema1 = diff.ewm(span=r, adjust=False).mean()
    ema2 = ema1.ewm(span=s, adjust=False).mean()
    abs_ema1 = abs_diff.ewm(span=r, adjust=False).mean()
    abs_ema2 = abs_ema1.ewm(span=s, adjust=False).mean()
    tsi = 100 * ema2 / (abs_ema2 + 1e-8)
    return float(tsi.iloc[-1]) if not pd.isna(tsi.iloc[-1]) else 0.0

def _coppock_proxy(close: pd.Series, roc1: int = 14, roc2: int = 11, wma: int = 10) -> float:
    roc_long = close.pct_change(roc1) * 100
    roc_short = close.pct_change(roc2) * 100
    roc_sum = roc_long + roc_short
    coppock = roc_sum.ewm(span=wma, adjust=False).mean()
    return float(coppock.iloc[-1]) if not pd.isna(coppock.iloc[-1]) else 0.0

def _obv_proxy(close: pd.Series, volume: pd.Series) -> float:
    direction = np.sign(close.diff()).fillna(0)
    obv = (direction * volume).cumsum()
    recent = obv.iloc[-1] - obv.iloc[-20] if len(obv) > 20 else 0
    return float(np.tanh(recent / (volume.mean() + 1e-8) * 0.1))

def _williams_r(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> float:
    hh = high.rolling(period).max()
    ll = low.rolling(period).min()
    wr = -100 * (hh - close) / (hh - ll + 1e-8)
    return float(wr.iloc[-1]) if not pd.isna(wr.iloc[-1]) else -50.0

def _mfi_proxy(high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series, period: int = 14) -> float:
    typical = (high + low + close) / 3
    raw_mf = typical * volume
    pos_mf = raw_mf.where(typical > typical.shift(1), 0).rolling(period).sum()
    neg_mf = raw_mf.where(typical < typical.shift(1), 0).rolling(period).sum()
    mfi = 100 - (100 / (1 + pos_mf / (neg_mf + 1e-8)))
    return float(mfi.iloc[-1]) if not pd.isna(mfi.iloc[-1]) else 50.0

def _ema_crossover_score(close: pd.Series) -> float:
    ema9 = close.ewm(span=9, adjust=False).mean()
    ema21 = close.ewm(span=21, adjust=False).mean()
    ema55 = close.ewm(span=55, adjust=False).mean()
    short_cross = np.tanh((ema9.iloc[-1] - ema21.iloc[-1]) / (close.iloc[-1] * 0.01 + 1e-8))
    long_cross = np.tanh((ema21.iloc[-1] - ema55.iloc[-1]) / (close.iloc[-1] * 0.02 + 1e-8))
    return float(0.6 * short_cross + 0.4 * long_cross)

def _stoch_rsi(close: pd.Series, period: int = 14) -> float:
    delta = close.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / (loss + 1e-8)
    rsi = 100 - (100 / (1 + rs))
    rsi = rsi.fillna(50)
    min_rsi = rsi.rolling(period).min()
    max_rsi = rsi.rolling(period).max()
    stoch = 100 * (rsi - min_rsi) / (max_rsi - min_rsi + 1e-8)
    return float(stoch.iloc[-1]) if not pd.isna(stoch.iloc[-1]) else 50.0

def _atr_proxy(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> float:
    prev_close = close.shift(1)
    tr = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    atr = tr.rolling(period).mean()
    return float(atr.iloc[-1] / (close.iloc[-1] + 1e-8)) if not pd.isna(atr.iloc[-1]) else 0.02

def _adx_proxy(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> float:
    up = high.diff()
    down = -low.diff()
    plus_dm = up.where((up > down) & (up > 0), 0)
    minus_dm = down.where((down > up) & (down > 0), 0)
    tr = pd.concat([high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()], axis=1).max(axis=1)
    plus_di = 100 * plus_dm.rolling(period).mean() / (tr.rolling(period).mean() + 1e-8)
    minus_di = 100 * minus_dm.rolling(period).mean() / (tr.rolling(period).mean() + 1e-8)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-8)
    adx = dx.rolling(period).mean()
    return float(adx.iloc[-1]) if not pd.isna(adx.iloc[-1]) else 20.0

def _cci_proxy(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 20) -> float:
    typical = (high + low + close) / 3
    sma = typical.rolling(period).mean()
    mad = typical.rolling(period).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    cci = (typical - sma) / (0.015 * mad + 1e-8)
    return float(cci.iloc[-1]) if not pd.isna(cci.iloc[-1]) else 0.0

def _roc_proxy(close: pd.Series, period: int = 12) -> float:
    roc = close.pct_change(period) * 100
    return float(roc.iloc[-1]) if not pd.isna(roc.iloc[-1]) else 0.0

def _bb_percent_b(close: pd.Series, period: int = 20, std_dev: float = 2.0) -> float:
    sma = close.rolling(period).mean()
    std = close.rolling(period).std()
    upper = sma + std_dev * std
    lower = sma - std_dev * std
    bb_b = (close - lower) / (upper - lower + 1e-8)
    return float(bb_b.iloc[-1]) if not pd.isna(bb_b.iloc[-1]) else 0.5

def _keltner_position(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 20, mult: float = 2.0) -> float:
    typical = (high + low + close) / 3
    ema = typical.ewm(span=period, adjust=False).mean()
    atr = _atr_proxy(high, low, close, period) * close.iloc[-1]
    upper = ema.iloc[-1] + mult * atr
    lower = ema.iloc[-1] - mult * atr
    pos = (close.iloc[-1] - lower) / (upper - lower + 1e-8)
    return float(np.clip(pos, 0, 1))

def _supertrend_proxy(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 10, mult: float = 3.0) -> float:
    atr = _atr_proxy(high, low, close, period) * close.iloc[-1]
    hl2 = (high + low) / 2
    basic_upper = hl2 + mult * atr
    basic_lower = hl2 - mult * atr
    if close.iloc[-1] > basic_upper.iloc[-1]:
        return 1.0
    elif close.iloc[-1] < basic_lower.iloc[-1]:
        return -1.0
    return 0.0

def _donchian_position(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 20) -> float:
    upper = high.rolling(period).max().iloc[-1]
    lower = low.rolling(period).min().iloc[-1]
    pos = (close.iloc[-1] - lower) / (upper - lower + 1e-8)
    return float(np.clip(pos, 0, 1))

def _aroon_proxy(high: pd.Series, low: pd.Series, period: int = 25) -> float:
    aroon_up = 100 * (period - (high.iloc[-period:].values[::-1].argmax() + 1)) / period
    aroon_down = 100 * (period - (low.iloc[-period:].values[::-1].argmin() + 1)) / period
    return float(np.tanh((aroon_up - aroon_down) / 50))

def _cmf_proxy(high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series, period: int = 20) -> float:
    mfm = ((close - low) - (high - close)) / (high - low + 1e-8)
    mfv = mfm * volume
    cmf = mfv.rolling(period).sum() / (volume.rolling(period).sum() + 1e-8)
    return float(cmf.iloc[-1]) if not pd.isna(cmf.iloc[-1]) else 0.0

def _fisher_proxy(high: pd.Series, low: pd.Series, period: int = 10) -> float:
    mid = (high + low) / 2
    min_mid = mid.rolling(period).min()
    max_mid = mid.rolling(period).max()
    value = 2 * ((mid - min_mid) / (max_mid - min_mid + 1e-8) - 0.5)
    value = value.clip(-0.999, 0.999)
    fisher = 0.5 * np.log((1 + value) / (1 - value + 1e-8))
    return float(fisher.iloc[-1]) if not pd.isna(fisher.iloc[-1]) else 0.0

def _hma_proxy(close: pd.Series, period: int = 16) -> float:
    half = int(period / 2)
    sqrt_p = int(np.sqrt(period))
    wma_half = close.rolling(half).mean()
    wma_full = close.rolling(period).mean()
    raw = 2 * wma_half - wma_full
    hma = raw.rolling(sqrt_p).mean()
    slope = (hma.iloc[-1] - hma.iloc[-5]) / (close.iloc[-1] * 0.01 + 1e-8) if len(hma) > 5 else 0
    return float(np.tanh(slope))

def _ultimate_oscillator_proxy(high: pd.Series, low: pd.Series, close: pd.Series, p1: int = 7, p2: int = 14, p3: int = 28) -> float:
    prev_close = close.shift(1)
    bp = close - pd.concat([low, prev_close], axis=1).min(axis=1)
    tr = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    avg1 = bp.rolling(p1).sum() / (tr.rolling(p1).sum() + 1e-8)
    avg2 = bp.rolling(p2).sum() / (tr.rolling(p2).sum() + 1e-8)
    avg3 = bp.rolling(p3).sum() / (tr.rolling(p3).sum() + 1e-8)
    uo = 100 * (4 * avg1 + 2 * avg2 + avg3) / 7
    return float(uo.iloc[-1]) if not pd.isna(uo.iloc[-1]) else 50.0

def _sar_proxy(high: pd.Series, low: pd.Series, close: pd.Series, af_start: float = 0.02, af_step: float = 0.02, af_max: float = 0.2) -> float:
    # Simplified Parabolic SAR direction proxy
    if len(close) < 10:
        return 0.0
    ep = high.iloc[-5:].max() if close.iloc[-1] > close.iloc[-5] else low.iloc[-5:].min()
    sar = close.iloc[-10]  # rough start
    direction = 1 if close.iloc[-1] > sar else -1
    return float(direction * np.tanh(abs(close.iloc[-1] - ep) / (close.iloc[-1] * 0.02 + 1e-8)))

def _ichimoku_strength(high: pd.Series, low: pd.Series, close: pd.Series, tenkan: int = 9, kijun: int = 26, senkou: int = 52) -> float:
    tenkan_sen = (high.rolling(tenkan).max() + low.rolling(tenkan).min()) / 2
    kijun_sen = (high.rolling(kijun).max() + low.rolling(kijun).min()) / 2
    senkou_a = ((tenkan_sen + kijun_sen) / 2).shift(kijun)
    senkou_b = ((high.rolling(senkou).max() + low.rolling(senkou).min()) / 2).shift(kijun)
    cloud_top = pd.concat([senkou_a, senkou_b], axis=1).max(axis=1)
    cloud_bottom = pd.concat([senkou_a, senkou_b], axis=1).min(axis=1)
    position = 0.0
    if close.iloc[-1] > cloud_top.iloc[-1]:
        position = 1.0
    elif close.iloc[-1] < cloud_bottom.iloc[-1]:
        position = -1.0
    conversion = np.tanh((tenkan_sen.iloc[-1] - kijun_sen.iloc[-1]) / (close.iloc[-1] * 0.01 + 1e-8))
    return float(0.6 * position + 0.4 * conversion)

def _trix_proxy(close: pd.Series, period: int = 15) -> float:
    ema1 = close.ewm(span=period, adjust=False).mean()
    ema2 = ema1.ewm(span=period, adjust=False).mean()
    ema3 = ema2.ewm(span=period, adjust=False).mean()
    trix = ema3.pct_change() * 100
    return float(trix.iloc[-1]) if not pd.isna(trix.iloc[-1]) else 0.0

def _pivot_points_proxy(high: pd.Series, low: pd.Series, close: pd.Series) -> float:
    # Classic pivot based on previous period (approx last bar)
    if len(close) < 2:
        return 0.5
    pp = (high.iloc[-2] + low.iloc[-2] + close.iloc[-2]) / 3
    pos = (close.iloc[-1] - pp) / (high.iloc[-1] - low.iloc[-1] + 1e-8)
    return float(np.tanh(pos))

def _entropy_proxy(close: pd.Series, window: int = 20) -> float:
    rets = close.pct_change().dropna().tail(window)
    if len(rets) < 5:
        return 0.0
    hist, _ = np.histogram(rets, bins=10)
    p = hist / hist.sum()
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p + 1e-8)))

def generate_signals(df: pd.DataFrame, asset_class: str = "major") -> List[Dict[str, Any]]:
    if len(df) < 60:
        return []
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]
    rsi_val = _rsi(close)
    macd_val = _macd_hist(close)
    tsi_val = _tsi_proxy(close)
    coppock_val = _coppock_proxy(close)
    obv_val = _obv_proxy(close, volume)
    wr_val = _williams_r(high, low, close)
    mfi_val = _mfi_proxy(high, low, close, volume)
    ema_cross_val = _ema_crossover_score(close)
    stoch_rsi_val = _stoch_rsi(close)
    atr_val = _atr_proxy(high, low, close)
    adx_val = _adx_proxy(high, low, close)
    cci_val = _cci_proxy(high, low, close)
    roc_val = _roc_proxy(close)
    bb_b_val = _bb_percent_b(close)
    keltner_val = _keltner_position(high, low, close)
    supertrend_val = _supertrend_proxy(high, low, close)
    donchian_val = _donchian_position(high, low, close)
    aroon_val = _aroon_proxy(high, low)
    cmf_val = _cmf_proxy(high, low, close, volume)
    fisher_val = _fisher_proxy(high, low)
    hma_val = _hma_proxy(close)
    uo_val = _ultimate_oscillator_proxy(high, low, close)
    sar_val = _sar_proxy(high, low, close)
    ichimoku_val = _ichimoku_strength(high, low, close)
    trix_val = _trix_proxy(close)
    pivot_val = _pivot_points_proxy(high, low, close)
    entropy_val = _entropy_proxy(close)

    vol_short = close.pct_change().rolling(10).std().iloc[-1] or 0.02
    vol_med = close.pct_change().rolling(20).std().iloc[-1] or 0.02
    vol_long = close.pct_change().rolling(50).std().iloc[-1] or 0.02 if len(close) > 50 else vol_med
    regime = "ranging"
    if vol_short > 0.05 and vol_med > 0.04:
        regime = "high_vol"
    elif vol_med > 0.025 and close.iloc[-1] > close.iloc[-20] and adx_val > 25:
        regime = "trending"
    elif vol_med > 0.03:
        regime = "volatile_trending"

    vol_conf = volume.iloc[-5:].mean() / (volume.mean() + 1e-8)
    vol_delta = (volume.iloc[-1] - volume.iloc[-10:].mean()) / (volume.mean() + 1e-8) if len(volume) > 10 else 0.0

    funding_influence = 0.0
    if "funding_proxy" in df.columns and asset_class == "perp":
        funding_influence = float(np.tanh(df["funding_proxy"].iloc[-1] * 1000))

    base_weights = {"momentum": 0.15, "trend": 0.19, "vol": 0.07, "entropy": 0.04, "volume": 0.08, "mfi": 0.03, "ema": 0.03, "stoch": 0.03, "adx": 0.03, "cci": 0.03, "roc": 0.02, "bb": 0.03, "keltner": 0.02, "super": 0.02, "donchian": 0.02, "aroon": 0.02, "cmf": 0.02, "fisher": 0.02, "hma": 0.02, "uo": 0.03, "sar": 0.03, "ichimoku": 0.03, "trix": 0.02, "pivot": 0.02}
    weights = {
        "major": {**base_weights, "trend": 0.21, "momentum": 0.14, "ichimoku": 0.04},
        "high_vol": {**base_weights, "momentum": 0.22, "volume": 0.10, "sar": 0.04},
        "meme": {**base_weights, "momentum": 0.25, "volume": 0.09, "entropy": 0.05},
        "stable": {**base_weights, "vol": 0.18, "entropy": 0.09, "momentum": 0.07},
        "defi": {**base_weights, "momentum": 0.19, "volume": 0.09},
        "perp": {**base_weights, "trend": 0.20, "momentum": 0.16, "sar": 0.04},
        "layer1": {**base_weights, "trend": 0.25, "momentum": 0.12, "ichimoku": 0.04},
        "layer2": {**base_weights, "momentum": 0.20, "volume": 0.09},
        "options_proxy": {**base_weights, "vol": 0.13, "momentum": 0.21},
        "yield": {**base_weights, "vol": 0.15, "entropy": 0.09, "momentum": 0.11},
    }.get(asset_class, base_weights)

    momentum_score = (np.tanh(rsi_val / 50 - 1) * 0.10 + np.tanh(tsi_val / 25) * 0.10 + np.tanh(coppock_val / 5) * 0.08 + np.tanh((wr_val + 50) / 50) * 0.08 + np.tanh(mfi_val / 50 - 1) * 0.08 + np.tanh(stoch_rsi_val / 50 - 1) * 0.08 + np.tanh(cci_val / 100) * 0.08 + np.tanh(roc_val / 5) * 0.06 + np.tanh(bb_b_val * 2 - 1) * 0.06 + np.tanh(fisher_val) * 0.08 + np.tanh(uo_val / 50 - 1) * 0.09 + np.tanh(trix_val / 0.5) * 0.08 + pivot_val * 0.05)
    trend_score = np.tanh(macd_val * 10) * 0.28 + ema_cross_val * 0.15 + np.tanh((adx_val - 25) / 15) * 0.12 + np.tanh(cci_val / 150) * 0.05 + supertrend_val * 0.08 + aroon_val * 0.06 + hma_val * 0.05 + np.tanh((uo_val - 50) / 30) * 0.07 + sar_val * 0.07 + ichimoku_val * 0.07
    vol_score = np.tanh((vol_med - 0.02) * 20) * -0.25 + np.tanh((atr_val - 0.02) * 30) * -0.18 + np.tanh((keltner_val - 0.5) * 2) * -0.12 + np.tanh((donchian_val - 0.5) * 2) * -0.10
    entropy_score = np.tanh((entropy_val - 2.5) * 2) * -0.3
    volume_score = np.tanh((vol_conf - 1) * 2) * 0.25 + obv_val * 0.25 + np.tanh(vol_delta * 2) * 0.12 + np.tanh(mfi_val / 50 - 1) * 0.12 + cmf_val * 0.26
    mfi_score = np.tanh(mfi_val / 50 - 1)
    ema_score = ema_cross_val
    stoch_score = np.tanh(stoch_rsi_val / 50 - 1)
    adx_score = np.tanh((adx_val - 20) / 15)
    cci_score = np.tanh(cci_val / 100)
    roc_score = np.tanh(roc_val / 5)
    bb_score = np.tanh(bb_b_val * 2 - 1)
    keltner_score = np.tanh((keltner_val - 0.5) * 2)
    super_score = supertrend_val
    donchian_score = np.tanh((donchian_val - 0.5) * 2)
    aroon_score = aroon_val
    cmf_score = cmf_val
    fisher_score = np.tanh(fisher_val)
    hma_score = hma_val
    uo_score = np.tanh(uo_val / 50 - 1)
    sar_score = sar_val
    ichimoku_score = ichimoku_val
    trix_score = np.tanh(trix_val / 0.5)
    pivot_score = pivot_val

    score = (
        weights["momentum"] * momentum_score +
        weights["trend"] * trend_score +
        weights["vol"] * vol_score +
        weights["entropy"] * entropy_score +
        weights["volume"] * volume_score +
        weights["mfi"] * mfi_score +
        weights["ema"] * ema_score +
        weights["stoch"] * stoch_score +
        weights["adx"] * adx_score +
        weights["cci"] * cci_score +
        weights["roc"] * roc_score +
        weights.get("bb", 0) * bb_score +
        weights.get("keltner", 0) * keltner_score +
        weights.get("super", 0) * super_score +
        weights.get("donchian", 0) * donchian_score +
        weights.get("aroon", 0) * aroon_score +
        weights.get("cmf", 0) * cmf_score +
        weights.get("fisher", 0) * fisher_score +
        weights.get("hma", 0) * hma_score +
        weights.get("uo", 0) * uo_score +
        weights.get("sar", 0) * sar_score +
        weights.get("ichimoku", 0) * ichimoku_score +
        weights.get("trix", 0) * trix_score +
        weights.get("pivot", 0) * pivot_score +
        funding_influence * 0.05
    )

    if (abs(tsi_val) > 40 or abs(coppock_val) > 10 or entropy_val > 3.5 or vol_short > 0.08 or
        abs(wr_val) > 90 or abs(obv_val) > 0.8 or mfi_val > 85 or mfi_val < 15 or
        abs(ema_cross_val) > 0.9 or stoch_rsi_val > 90 or stoch_rsi_val < 10 or
        atr_val > 0.05 or adx_val < 15 or abs(cci_val) > 200 or abs(roc_val) > 15 or
        bb_b_val > 0.95 or bb_b_val < 0.05 or abs(keltner_val - 0.5) > 0.45 or
        abs(donchian_val - 0.5) > 0.45 or abs(aroon_val) > 0.9 or abs(cmf_val) > 0.3 or
        abs(fisher_val) > 2.5 or abs(hma_val) > 0.9 or uo_val > 70 or uo_val < 30 or
        abs(sar_val) > 0.85 or abs(ichimoku_val) > 0.85 or abs(trix_val) > 1.5 or abs(pivot_val) > 0.8):
        score *= 0.3

    adaptive_thresh = 0.08 if regime == "ranging" else 0.05 if regime == "trending" else 0.12
    if adx_val > 30:
        adaptive_thresh *= 0.9

    signals = []
    last_close = float(close.iloc[-1])
    signal_data = {
        "asset_class": asset_class,
        "regime": regime,
        "price": last_close,
        "score": float(score),
        "rsi": float(rsi_val),
        "tsi": float(tsi_val),
        "coppock": float(coppock_val),
        "obv": float(obv_val),
        "williams_r": float(wr_val),
        "mfi": float(mfi_val),
        "ema_cross": float(ema_cross_val),
        "stoch_rsi": float(stoch_rsi_val),
        "atr": float(atr_val),
        "adx": float(adx_val),
        "cci": float(cci_val),
        "roc": float(roc_val),
        "bb_percent_b": float(bb_b_val),
        "keltner_pos": float(keltner_val),
        "supertrend": float(supertrend_val),
        "donchian_pos": float(donchian_val),
        "aroon": float(aroon_val),
        "cmf": float(cmf_val),
        "fisher": float(fisher_val),
        "hma": float(hma_val),
        "ultimate_osc": float(uo_val),
        "sar": float(sar_val),
        "ichimoku": float(ichimoku_val),
        "trix": float(trix_val),
        "pivot": float(pivot_val),
        "entropy": float(entropy_val),
        "vol_conf": float(vol_conf),
        "vol_delta": float(vol_delta),
        "funding_influence": float(funding_influence),
    }
    if score > adaptive_thresh:
        signals.append({**signal_data, "side": "buy", "reason": "multi_factor_bullish_v184"})
    elif score < -adaptive_thresh:
        signals.append({**signal_data, "side": "sell", "reason": "multi_factor_bearish_v184"})
    return signals
