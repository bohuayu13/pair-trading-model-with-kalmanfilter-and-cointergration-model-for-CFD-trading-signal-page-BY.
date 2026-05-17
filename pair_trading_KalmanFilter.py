#!/usr/bin/env python3
"""
KF配对交易 每日信号脚本 — 基于 pair_trading_KalmanFilter_v7.xlsx 模型
用法: python pair_trading_KalmanFilter.py
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from statsmodels.tsa.stattools import adfuller

# ╔══════════════════════════════════════════════════════════════╗
# ║  可调参数 — 在这里修改                                        ║
# ╚══════════════════════════════════════════════════════════════╝

# ── 信号开关 (选择跑哪个策略, 或一起跑) ──
ENABLE_PAIR_SIGNALS   = True   # Pair (KF) 信号
ENABLE_BASKET_SIGNALS = False  # Basket (协整) 信号

# ── 资金/仓位 ──
MARGIN_PER_LEG_A = 10          # ← 资产A的保证金(美元)

# ── 配对列表 ──
PAIRS = [
    # ── 科技配对 (使用全局默认参数: E±2.0, X±0.5, RW60, MH3) ──
    {"name": "AAPL/ANET",  "A": "AAPL", "B": "ANET"},   # 消费×网络
    {"name": "ORCL/VRT",   "A": "ORCL", "B": "VRT"},     # 云DB×基建
    {"name": "MRVL/ANET",  "A": "MRVL", "B": "ANET"},    # 芯片×网络
    {"name": "LRCX/ANET",  "A": "LRCX", "B": "ANET"},    # 设备×网络
    {"name": "NVDA/NVT",   "A": "NVDA", "B": "NVT"},     # 芯片×电力
    {"name": "INTC/ORCL",  "A": "INTC", "B": "ORCL"},    # 芯片×云DB
    # ── 金融配对 (独立参数: E±2.5, X±0.25, RW50, MH5) ──
     #{"name": "GS/MS",      "A": "GS",   "B": "MS",
      #"rw": 50, "z_entry_up": 2.5, "z_entry_dn": -2.5,
      #"z_exit_up": 0.25, "z_exit_dn": -0.25, "max_hold": 5},   # 投行×投行
    {"name": "C/BCS",      "A": "C",    "B": "BCS",
     "rw": 50, "z_entry_up": 2.5, "z_entry_dn": -2.5,
     "z_exit_up": 0.25, "z_exit_dn": -0.25, "max_hold": 5},   # 美商银×欧银
]

# ── KF参数 (与Excel一致) ──
KF_DELTA   = 0.0001           # 过程噪声 (beta变化速度)
KF_VE      = 0.001            # 观测噪声 (spread波动)
RW         = 60               # Z-score滚动窗口
Z_ENTRY_UP = 2.0              # Z >= 2 → SHORT
Z_ENTRY_DN = -2.0             # Z <= -2 → LONG
Z_EXIT_UP  = 0.5              # Z <= 0.5 → 平SHORT
Z_EXIT_DN  = -0.5             # Z >= -0.5 → 平LONG
BETA_MIN   = 0.2              # beta合理范围下限
BETA_MAX   = 3.0              # beta合理范围上限
BETA_INIT  = 1.0
P_INIT     = 1.0
MAX_HOLD   = 3                # 最大持仓天数, 超过则以收盘价强制平仓

# ── 数据 ──
LOOKBACK_DAYS = 200            # 拉取天数 (前60天为KF热身期, 后120天为有效信号)

# ╔══════════════════════════════════════════════════════════════╗
# ║  Cointegration Basket 参数 (可调)                             ║
# ╚══════════════════════════════════════════════════════════════╝

# ── Basket 列表 (协整篮子, 使用 Johansen + 滚动 β) ──
BASKETS = [
    {
        "name": "Cloud-Triple",
        "tickers": ["MSFT", "GOOGL", "AMZN"],
        "train_window": 40, "rebalance_freq": 20, "rw": 30,
        "z_entry_up": 1.2, "z_entry_dn": -1.2,
        "z_exit_up": 0.0, "z_exit_dn": 0.0,
        "max_hold": 15,
    },
]

# ── Basket 全局默认 (未 per-basket 覆盖时生效) ──
B_TRAIN_WINDOW   = 40          # β 估计窗口
B_REBALANCE_FREQ = 20          # β 重估频率
B_RW             = 30          # Z-score 滚动窗口
B_Z_ENTRY_UP     = 1.2
B_Z_ENTRY_DN     = -1.2
B_Z_EXIT_UP      = 0.0
B_Z_EXIT_DN      = 0.0
B_MAX_HOLD       = 15

# ── Johansen 参数 ──
JOHANSEN_DET_ORDER = 0         # 0 = spread 含常数项
JOHANSEN_K_AR_DIFF = 1         # VAR 滞后阶数

# ── Basket 仓位 / 成本 ──
B_BASE_NOTIONAL      = 20      # 每次开 basket 总 notional ($)
B_COMMISSION_PER_LEG = 0.0025  # 单腿单边佣金 (0.25%)
B_LEVERAGE           = 5       # 杠杆 (仅净利)

# ── Basket β 稳定性 / 熔断 ──
B_BETA_COSINE_MIN  = 0.85      # 新旧 β 余弦下限 (警告)
B_BETA_COSINE_GATE = 0.50      # 开仓熔断: 最近 cosine < 此值 → 禁入场
B_BETA_NORM_MAX    = 10.0      # 单腿 β 绝对值上限
B_SINGLE_LEG_SHOCK = 0.08      # 单日 ±8% → 整 basket 平仓

# ── Basket 健康度阈值 ──
B_ADF_PVAL_MAX    = 0.05
B_HALFLIFE_MAX    = 20
B_SPREAD_VOL_MIN  = 0.005


def get_pair_params(pair):
    """获取配对的参数 (支持per-pair覆盖, 未指定则用全局默认值)"""
    return {
        "rw":         pair.get("rw", RW),
        "z_entry_up": pair.get("z_entry_up", Z_ENTRY_UP),
        "z_entry_dn": pair.get("z_entry_dn", Z_ENTRY_DN),
        "z_exit_up":  pair.get("z_exit_up", Z_EXIT_UP),
        "z_exit_dn":  pair.get("z_exit_dn", Z_EXIT_DN),
        "max_hold":   pair.get("max_hold", MAX_HOLD),
    }


def get_basket_params(b):
    """获取 basket 参数 (支持 per-basket 覆盖)"""
    return {
        "train_window":   b.get("train_window",   B_TRAIN_WINDOW),
        "rebalance_freq": b.get("rebalance_freq", B_REBALANCE_FREQ),
        "rw":             b.get("rw",             B_RW),
        "z_entry_up":     b.get("z_entry_up",     B_Z_ENTRY_UP),
        "z_entry_dn":     b.get("z_entry_dn",     B_Z_ENTRY_DN),
        "z_exit_up":      b.get("z_exit_up",      B_Z_EXIT_UP),
        "z_exit_dn":      b.get("z_exit_dn",      B_Z_EXIT_DN),
        "max_hold":       b.get("max_hold",       B_MAX_HOLD),
    }


# ╔══════════════════════════════════════════════════════════════╗
# ║  配对健康度检测                                                  ║
# ╚══════════════════════════════════════════════════════════════╝

# ── 健康度阈值 ──
BETA_STD_MAX  = 0.10   # beta近30天标准差上限
ADF_PVAL_MAX  = 0.05   # ADF p值上限 (越小越平稳)
HALFLIFE_MAX  = 10     # 半衰期上限 (天)
SPREAD_VOL_MIN = 0.005 # spread近120天标准差下限 (低于此值利润空间不足)


def check_pair_health(prices_a, prices_b, spread, beta):
    """
    量化检测配对关系是否稳定.
    返回 dict: {metric_name: (value, passed, threshold_str)}
    """
    results = {}

    # 1. Beta稳定性 (近30天beta的标准差)
    beta_recent = beta[-30:]
    beta_std = np.std(beta_recent, ddof=1)
    results["Beta Vol"] = (beta_std, beta_std <= BETA_STD_MAX, f"≤{BETA_STD_MAX}")

    # 2. Spread平稳性 (ADF检验)
    try:
        adf_result = adfuller(spread[-120:], maxlag=10, autolag="AIC")
        adf_pval = adf_result[1]
    except Exception:
        adf_pval = 1.0
    results["ADF p-val"] = (adf_pval, adf_pval <= ADF_PVAL_MAX, f"≤{ADF_PVAL_MAX}")

    # 3. 均值回归半衰期 (OLS: delta_spread = lambda * spread_lag + e)
    sp = spread[-120:]
    sp_lag = sp[:-1]
    sp_diff = np.diff(sp)
    if np.std(sp_lag) > 1e-10:
        lam = np.polyfit(sp_lag - np.mean(sp_lag), sp_diff, 1)[0]
        halflife = -np.log(2) / lam if lam < 0 else 999
    else:
        halflife = 999
    results["Half-life"] = (halflife, halflife <= HALFLIFE_MAX, f"≤{HALFLIFE_MAX}d")

    # 4. Spread波动率 (近120天标准差, 过低说明利润空间不足)
    spread_vol = np.std(spread[-120:], ddof=1)
    results["Spread Vol"] = (spread_vol, spread_vol >= SPREAD_VOL_MIN, f"≥{SPREAD_VOL_MIN}")

    return results


def format_health(health):
    """格式化健康度输出, 返回 (summary_line, detail_line, n_fail)"""
    parts = []
    n_fail = 0
    for name, (val, passed, thresh) in health.items():
        mark = "✓" if passed else "✗"
        if not passed:
            n_fail += 1
        if name == "Half-life":
            parts.append(f"{name}: {val:.1f}d ({thresh}{mark})")
        elif name == "ADF p-val":
            parts.append(f"{name}: {val:.3f} ({thresh}{mark})")
        else:
            parts.append(f"{name}: {val:.2f} ({thresh}{mark})")

    if n_fail >= 3:
        status = "🔴 Danger (危险) — Pause trading"
    elif n_fail == 2:
        status = "⚠ Warning (警告)"
    elif n_fail == 1:
        status = "⚠ Watch (观察)"
    else:
        status = "✓ Stable (稳定)"

    detail = "  ".join(parts)
    return status, detail, n_fail


# ╔══════════════════════════════════════════════════════════════╗
# ║  Basket 核心函数 (Johansen + 滚动 β)                          ║
# ╚══════════════════════════════════════════════════════════════╝

def johansen_estimate(log_prices):
    """Johansen 协整检验. log_prices shape (T,N).
    返回 (beta, trace_stats, cv_5pct, rank, max_eig). β 归一化 β[0]=1."""
    from statsmodels.tsa.vector_ar.vecm import coint_johansen
    result = coint_johansen(log_prices, det_order=JOHANSEN_DET_ORDER,
                            k_ar_diff=JOHANSEN_K_AR_DIFF)
    trace_stats = result.lr1
    cv_5pct = result.cvt[:, 1]
    rank = 0
    for i in range(len(trace_stats)):
        if trace_stats[i] > cv_5pct[i]:
            rank = i + 1
        else:
            break
    beta = result.evec[:, 0].copy()
    if abs(beta[0]) < 1e-10:
        idx = int(np.argmax(np.abs(beta)))
        beta = beta / beta[idx]
    else:
        beta = beta / beta[0]
    return beta, trace_stats, cv_5pct, rank, result.eig[0]


def compute_spread(log_prices, beta):
    """spread = β'·log(P)"""
    return log_prices @ beta


def compute_rolling_zscore(spread, rw):
    """滚动 Z-score, 前 rw 天用累积均值/标准差"""
    n = len(spread)
    z = np.zeros(n)
    for i in range(1, n):
        w = min(i + 1, rw)
        s = spread[max(0, i - w + 1): i + 1]
        mu = np.mean(s)
        sd = max(np.std(s, ddof=1), 1e-8) if len(s) > 1 else 1e-8
        z[i] = (spread[i] - mu) / sd
    return z


def rolling_beta_estimation(log_prices_df, train_window, rebalance_freq):
    """End-anchored 滚动 β: 重估日从最后一天往前倒推 T-1, T-1-rf, ...
    返回 (beta_series shape (T,N), beta_history list)"""
    T = len(log_prices_df)
    N = log_prices_df.shape[1]
    beta_series = np.full((T, N), np.nan)
    beta_history = []
    prev_beta = None

    estim_points = set()
    p = T - 1
    while p >= train_window - 1:
        estim_points.add(p)
        p -= rebalance_freq
    estim_points.add(train_window - 1)

    for t in range(T):
        if t in estim_points and t + 1 >= train_window:
            window_data = log_prices_df.iloc[t - train_window + 1: t + 1].values
            try:
                beta, trace, cv, rank, max_eig = johansen_estimate(window_data)
                cosine = 1.0
                if prev_beta is not None:
                    cosine = float(np.dot(beta, prev_beta) /
                                   (np.linalg.norm(beta) * np.linalg.norm(prev_beta) + 1e-10))
                    if cosine < 0:
                        beta = -beta
                        cosine = -cosine
                beta_history.append({
                    "date_idx": t, "beta": beta, "max_eig": max_eig, "rank": rank,
                    "trace_stat_r0": trace[0], "cv_5pct_r0": cv[0],
                    "cosine_vs_prev": cosine,
                })
                prev_beta = beta
            except Exception:
                beta = prev_beta if prev_beta is not None else np.zeros(N)
        if prev_beta is not None:
            beta_series[t] = prev_beta

    return beta_series, beta_history


def check_basket_health(spread, beta_history, log_prices_df, rw):
    """返回 {metric: (value, passed, threshold_str)}"""
    results = {}
    sp = spread[-120:] if len(spread) >= 120 else spread
    sp = sp[~np.isnan(sp)]

    try:
        adf_p = adfuller(sp, maxlag=10, autolag="AIC")[1]
    except Exception:
        adf_p = 1.0
    results["ADF p-val"] = (adf_p, adf_p <= B_ADF_PVAL_MAX, f"≤{B_ADF_PVAL_MAX}")

    if len(sp) > 30:
        sp_lag = sp[:-1]; sp_diff = np.diff(sp)
        if np.std(sp_lag) > 1e-10:
            lam = np.polyfit(sp_lag - np.mean(sp_lag), sp_diff, 1)[0]
            halflife = -np.log(2) / lam if lam < 0 else 999
        else:
            halflife = 999
    else:
        halflife = 999
    results["Half-life"] = (halflife, halflife <= B_HALFLIFE_MAX, f"≤{B_HALFLIFE_MAX}d")

    sp_vol = float(np.std(sp, ddof=1)) if len(sp) > 1 else 0.0
    results["Spread Vol"] = (sp_vol, sp_vol >= B_SPREAD_VOL_MIN, f"≥{B_SPREAD_VOL_MIN}")

    if beta_history:
        last = beta_history[-1]
        trace_pass = last["trace_stat_r0"] > last["cv_5pct_r0"]
        ratio = last["trace_stat_r0"] / max(last["cv_5pct_r0"], 1e-8)
        results["Trace/CV"] = (ratio, trace_pass, "≥1.0")

    if len(beta_history) >= 2:
        recent = beta_history[-3:] if len(beta_history) >= 3 else beta_history[-2:]
        cosines = [h["cosine_vs_prev"] for h in recent[1:] if h["cosine_vs_prev"] is not None]
        avg_cos = float(np.mean(cosines)) if cosines else 1.0
        results["β Stability"] = (avg_cos, avg_cos >= B_BETA_COSINE_MIN, f"≥{B_BETA_COSINE_MIN}")

    return results


def format_basket_health(health):
    """同 format_health, 但显示精度针对 basket 调整"""
    parts = []
    n_fail = 0
    for name, (val, passed, thresh) in health.items():
        mark = "✓" if passed else "✗"
        if not passed:
            n_fail += 1
        if name == "Half-life":
            parts.append(f"{name}: {val:.1f}d ({thresh}{mark})")
        elif name == "ADF p-val":
            parts.append(f"{name}: {val:.3f} ({thresh}{mark})")
        elif name == "Trace/CV":
            parts.append(f"{name}: {val:.2f} ({thresh}{mark})")
        elif name == "β Stability":
            parts.append(f"{name}: {val:.3f} ({thresh}{mark})")
        else:
            parts.append(f"{name}: {val:.4f} ({thresh}{mark})")
    if n_fail >= 3:
        status = "🔴 Danger — Pause trading"
    elif n_fail == 2:
        status = "⚠ Warning"
    elif n_fail == 1:
        status = "⚠ Watch"
    else:
        status = "✓ Stable"
    return status, "  ".join(parts), n_fail


def run_basket_signal(basket, prices_df):
    """估 β + spread + z, 返回 snapshot 或错误信息"""
    tickers = basket["tickers"]
    params = get_basket_params(basket)
    missing = [t for t in tickers if t not in prices_df.columns]
    if missing:
        return None, f"missing tickers: {missing}"

    c_df = prices_df[tickers]
    log_prices = np.log(c_df)
    n = len(log_prices)
    need = params["train_window"] + params["rw"] + 5
    if n < need:
        return None, f"insufficient data ({n}d, need ≥{need}d)"

    beta_series, beta_history = rolling_beta_estimation(
        log_prices, params["train_window"], params["rebalance_freq"])

    spread = np.zeros(n)
    for i in range(n):
        if not np.isnan(beta_series[i]).any():
            spread[i] = float(np.dot(log_prices.values[i], beta_series[i]))
    z = compute_rolling_zscore(spread, params["rw"])
    health = check_basket_health(spread, beta_history, log_prices, params["rw"])

    i = n - 1
    curr_beta = beta_series[i]
    beta_suspended = np.isnan(curr_beta).any() or \
        np.max(np.abs(np.nan_to_num(curr_beta))) > B_BETA_NORM_MAX
    if beta_suspended and beta_history:
        curr_beta = beta_history[-1]["beta"]
    last_cosine = beta_history[-1]["cosine_vs_prev"] if beta_history else 1.0

    return {
        "name": basket["name"], "tickers": tickers, "params": params,
        "beta": curr_beta, "beta_suspended": beta_suspended,
        "last_cosine": last_cosine,
        "z": z[i], "spread": spread[i],
        "prices": c_df.iloc[-1].values, "date": c_df.index[-1],
        "health": health,
        "n_history": len(beta_history),
    }, None


def format_basket_signal(snap):
    """格式化 basket 信号"""
    tickers = snap["tickers"]; beta = snap["beta"]; z = snap["z"]
    params = snap["params"]; prices = snap["prices"]
    lines = []
    lines.append(f"  {'─'*58}")
    beta_tag = "[" + ", ".join(f"{t}:{b:+.3f}" for t, b in zip(tickers, beta)) + "]"
    suspend = "  (⚠β suspended, last valid)" if snap["beta_suspended"] else ""
    lines.append(f"  {snap['name']:<14}  β = {beta_tag}{suspend}")

    if z >= params["z_entry_up"]:
        signal = "→ SHORT spread (卖第1腿, 其他腿反向)"
    elif z <= params["z_entry_dn"]:
        signal = "→ LONG spread (买第1腿, 其他腿反向)"
    elif abs(z) < max(abs(params["z_exit_up"]), abs(params["z_exit_dn"]), 0.3):
        signal = "→ Neutral (观望)"
    else:
        signal = "→ —"
    lines.append(f"  Current: Z = {z:+.2f}  {signal}")

    gated = snap["last_cosine"] < B_BETA_COSINE_GATE
    is_new = (z >= params["z_entry_up"] or z <= params["z_entry_dn"])
    if is_new and gated:
        lines.append(f"  Action:  ⛔ β熔断 (cosine={snap['last_cosine']:.2f} < {B_BETA_COSINE_GATE}), 禁入场")
    elif is_new:
        direction = -1 if z >= params["z_entry_up"] else 1
        action = "🔴 NEW OPEN" if direction == -1 else "🟢 NEW OPEN"
        abs_beta = np.abs(beta)
        weights = abs_beta / abs_beta.sum()
        lines.append(f"  Action:  {action}")
        lines.append(f"  ┌─ Trade Order (total ${B_BASE_NOTIONAL}) {'─'*24}")
        for i, t in enumerate(tickers):
            notional = B_BASE_NOTIONAL * weights[i]
            if direction == -1:
                side = "SELL" if beta[i] > 0 else "BUY "
            else:
                side = "BUY " if beta[i] > 0 else "SELL"
            lines.append(f"  │  {side} {t:<6} ${notional:>5.2f} @ ${prices[i]:>7.2f}  (β={beta[i]:+.3f})")
        lines.append(f"  └{'─'*46}")
    else:
        lines.append(f"  Action:  Flat (空仓)")

    status, detail, _ = format_basket_health(snap["health"])
    lines.append(f"  Health:  {status}")
    lines.append(f"    {detail}")
    return "\n".join(lines)


# ╔══════════════════════════════════════════════════════════════╗
# ║  核心函数                                                     ║
# ╚══════════════════════════════════════════════════════════════╝

def fetch_prices(tickers, days=LOOKBACK_DAYS):
    """用yfinance拉取收盘价, 返回 pd.DataFrame (日期索引, 列=ticker), 按日期内连接对齐"""
    import yfinance as yf
    import time
    end = datetime.now()
    start = end - timedelta(days=int(days * 1.5))  # 多拉一些防止节假日不够

    unique_tickers = list(set(tickers))
    print(f"  Fetching: {', '.join(unique_tickers)} ...", flush=True)

    series = {}

    # 先尝试批量下载
    try:
        data = yf.download(unique_tickers, start=start, end=end, progress=False)
        for t in unique_tickers:
            try:
                if len(unique_tickers) == 1:
                    col = data["Close"].dropna()
                else:
                    col = data["Close"][t].dropna()
                if len(col) > 0:
                    series[t] = col
            except Exception as e:
                print(f"  ⚠ {t} parse failed: {e}")
    except Exception as e:
        print(f"  ⚠ Batch download failed: {e}")

    # 对失败的ticker逐个重试
    failed = [t for t in unique_tickers if t not in series]
    for t in failed:
        print(f"  ↳ Retry {t} ...", end=" ", flush=True)
        for attempt in range(3):
            try:
                time.sleep(1)
                d = yf.download(t, start=start, end=end, progress=False)
                col = d["Close"].dropna()
                if len(col) > 0:
                    series[t] = col
                    print("✓")
                    break
            except Exception as e:
                if attempt == 2:
                    print(f"✗ {e}")
        else:
            print("✗ failed")

    if not series:
        print("  Done: 0 ok")
        return pd.DataFrame()

    # Inner-join on dates so all tickers share the same trading days
    df = pd.DataFrame(series).dropna().tail(days)

    ok = len(df.columns)
    print(f"  Done: {ok}/{len(unique_tickers)} ok ({len(df)}d)")
    return df


def kalman_filter(prices_a, prices_b, rw=RW):
    """
    运行卡尔曼滤波, 返回:
      beta[], P[], spread[], z_score[]
    与Excel F/G/H/K列完全一致
    """
    n = len(prices_a)
    lnA = np.log(prices_a)
    lnB = np.log(prices_b)

    beta = np.zeros(n);  beta[0] = BETA_INIT
    P    = np.zeros(n);  P[0]    = P_INIT
    spread = np.zeros(n)
    z = np.zeros(n)

    spread[0] = lnA[0] - beta[0] * lnB[0]

    for i in range(1, n):
        P_pred = P[i-1] + KF_DELTA
        # 当lnB接近0 (价格接近$1) 时跳过更新, 避免数值不稳定
        if abs(lnB[i]) < 1e-8:
            beta[i] = beta[i-1]
            P[i] = P_pred
        else:
            K_gain = P_pred * lnB[i] / (lnB[i]**2 * P_pred + KF_VE)
            beta[i] = beta[i-1] + K_gain * (lnA[i] - beta[i-1] * lnB[i])
            P[i] = (1 - K_gain * lnB[i]) * P_pred
        spread[i] = lnA[i] - beta[i] * lnB[i]

    # Z-score (rolling)
    for i in range(1, n):
        w = min(i + 1, rw)
        s = spread[max(0, i - w + 1): i + 1]
        mu = np.mean(s)
        std = max(np.std(s, ddof=1), 0.0001) if len(s) > 1 else 0.0001
        z[i] = (spread[i] - mu) / std

    return beta, P, spread, z


def run_position_tracker(prices_a, prices_b, beta, z,
                         z_entry_up=Z_ENTRY_UP, z_entry_dn=Z_ENTRY_DN,
                         z_exit_up=Z_EXIT_UP, z_exit_dn=Z_EXIT_DN,
                         max_hold=MAX_HOLD):
    """
    仓位状态机, 与Excel M/N/O/P/Q/R列一致
    返回: pos[], entry_a[], entry_b[], entry_beta[], cum_pnl[], hold_days[]
    """
    n = len(prices_a)
    direction = np.zeros(n)  # M列
    pos       = np.zeros(n)  # N列
    entry_a   = np.zeros(n)  # O列
    entry_b   = np.zeros(n)  # P列
    entry_beta= np.zeros(n)  # Q列
    cum_pnl   = np.zeros(n)  # R列
    hold_days = np.zeros(n, dtype=int)

    for i in range(n):
        # Direction signal
        if z[i] >= z_entry_up:
            direction[i] = -1
        elif z[i] <= z_entry_dn:
            direction[i] = 1

        if i == 0:
            pos[i] = direction[i]
            if direction[i] != 0:
                entry_a[i] = prices_a[i]
                entry_b[i] = prices_b[i]
                entry_beta[i] = beta[i]
                hold_days[i] = 1
            continue

        # State machine
        if pos[i-1] == 0:
            pos[i] = direction[i]
            if direction[i] != 0:
                entry_a[i] = prices_a[i]
                entry_b[i] = prices_b[i]
                entry_beta[i] = beta[i]
                hold_days[i] = 1
        elif pos[i-1] != 0:
            entry_a[i] = entry_a[i-1]
            entry_b[i] = entry_b[i-1]
            entry_beta[i] = entry_beta[i-1]
            hold_days[i] = hold_days[i-1] + 1

            cp = pos[i-1] * ((prices_a[i] - entry_a[i]) / entry_a[i]
                             - entry_beta[i] * (prices_b[i] - entry_b[i]) / entry_b[i])
            cum_pnl[i] = cp

            # 平仓判断: z-score信号 或 超过最大持仓天数(以收盘价强制平仓)
            normal_exit = (pos[i-1] == -1 and z[i] <= z_exit_up) or \
                          (pos[i-1] == 1 and z[i] >= z_exit_dn)
            forced_exit = hold_days[i] > max_hold

            if normal_exit or forced_exit:
                pos[i] = 0
                hold_days[i] = 0
            else:
                pos[i] = pos[i-1]

    return pos, entry_a, entry_b, entry_beta, cum_pnl, hold_days


def format_signal(pair, prices_df, beta, z, pos, entry_a, entry_b, entry_beta, cum_pnl, hold_days):
    """格式化输出单个配对的信号"""
    pp = get_pair_params(pair)

    a_name, b_name = pair["A"], pair["B"]
    i = len(z) - 1  # 最新一天

    price_a = prices_df[a_name].iloc[-1]
    price_b = prices_df[b_name].iloc[-1]
    curr_beta = beta[i]
    curr_z = z[i]
    curr_pos = pos[i]
    prev_pos = pos[i-1] if i > 0 else 0

    # 仓位大小计算
    margin_a = MARGIN_PER_LEG_A
    margin_b = round(margin_a * abs(curr_beta), 2)

    # 信号文字
    if curr_z >= pp["z_entry_up"]:
        signal = "SHORT (卖A/买B)"
    elif curr_z <= pp["z_entry_dn"]:
        signal = "LONG (买A/卖B)"
    elif abs(curr_z) < abs(pp["z_exit_up"]):
        signal = "Neutral (观望)"
    else:
        signal = "—"

    # Status change detection
    max_hold = pp["max_hold"]
    prev_hold = hold_days[i-1] if i > 0 else 0
    if prev_pos == 0 and curr_pos != 0:
        action = "🔴 New Open (新开仓)" if curr_pos == -1 else "🟢 New Open (新开仓)"
    elif prev_pos != 0 and curr_pos == 0 and prev_hold >= max_hold:
        action = f"⏰ Force Close (强制平仓) — held {prev_hold}d, max reached"
    elif prev_pos != 0 and curr_pos == 0:
        action = "✅ Signal Close (信号平仓)"
    elif curr_pos != 0:
        action = f"Holding (持仓) day {hold_days[i]}/{max_hold}  PnL={cum_pnl[i]*100:+.2f}%"
    else:
        action = "Flat (空仓)"

    # Entry info
    sl_info = ""
    if curr_pos != 0 and entry_a[i] > 0:
        ea, eb, ebeta = entry_a[i], entry_b[i], entry_beta[i]
        sl_info = f"  Entry (入场): {a_name}=${ea:.2f}  {b_name}=${eb:.2f}  beta={ebeta:.3f}"

    # Output
    output = []
    output.append(f"  {'─'*55}")
    output.append(f"  {pair['name']:<12} Z={curr_z:>+6.2f}  beta={curr_beta:.3f}  → {signal}")
    output.append(f"  Status: {action}")

    if prev_pos == 0 and curr_pos != 0:
        # New open — show trade instructions
        if curr_pos == -1:
            output.append(f"  ┌─ Trade Order (操作指令) ──────────────────────────┐")
            output.append(f"  │  SELL {a_name:<5} margin ${margin_a:.2f} @ ${price_a:.2f}            │")
            output.append(f"  │  BUY  {b_name:<5} margin ${margin_b:.2f} @ ${price_b:.2f}  (β={curr_beta:.3f}) │")
            output.append(f"  └──────────────────────────────────────────────┘")
        else:
            output.append(f"  ┌─ Trade Order (操作指令) ──────────────────────────┐")
            output.append(f"  │  BUY  {a_name:<5} margin ${margin_a:.2f} @ ${price_a:.2f}            │")
            output.append(f"  │  SELL {b_name:<5} margin ${margin_b:.2f} @ ${price_b:.2f}  (β={curr_beta:.3f}) │")
            output.append(f"  └──────────────────────────────────────────────┘")

    if curr_pos != 0:
        if curr_pos == -1:   # SHORT pair: short A, long B (卖A/买B)
            output.append(
                f"  Position (仓位): SHORT {a_name} ${margin_a:.2f} @ ${price_a:.2f}  |  "
                f"LONG  {b_name} ${margin_b:.2f} @ ${price_b:.2f}   Total ${margin_a + margin_b:.2f}"
            )
        else:                # LONG pair: long A, short B (买A/卖B)
            output.append(
                f"  Position (仓位): LONG  {a_name} ${margin_a:.2f} @ ${price_a:.2f}  |  "
                f"SHORT {b_name} ${margin_b:.2f} @ ${price_b:.2f}   Total ${margin_a + margin_b:.2f}"
            )

    if sl_info:
        output.append(sl_info)

    return "\n".join(output), curr_pos, abs(curr_beta)


# ╔══════════════════════════════════════════════════════════════╗
# ║  主程序                                                      ║
# ╚══════════════════════════════════════════════════════════════╝

def check_ticker_exposure(results):
    """
    检查ticker反向暴露冲突.
    返回:
      blocked: set of pair names — 已有仓位与新开仓方向相反, 阻止开仓
      warnings: list of str — 需要提示用户的冲突信息
    """
    # 构建 ticker → [(pair_name, direction, is_new_open)] 映射
    # direction: "long" / "short" 指该ticker在该配对中的方向
    ticker_map = {}  # ticker → list of (pair_name, ticker_dir, is_new_open)

    for r in results:
        if r["curr_pos"] == 0:
            continue
        pair_name = r["pair"]["name"]
        a_ticker, b_ticker = r["pair"]["A"], r["pair"]["B"]
        is_new = r["is_new_open"]

        if r["curr_pos"] == -1:  # SHORT pair: 卖A 买B
            a_dir, b_dir = "short", "long"
        else:  # LONG pair: 买A 卖B
            a_dir, b_dir = "long", "short"

        for ticker, direction in [(a_ticker, a_dir), (b_ticker, b_dir)]:
            ticker_map.setdefault(ticker, []).append((pair_name, direction, is_new))

    blocked = set()
    warnings = []

    for ticker, entries in ticker_map.items():
        dirs = set(d for _, d, _ in entries)
        if len(dirs) <= 1:
            continue
        # 同一ticker存在多个方向 — 有冲突
        new_entries = [(p, d) for p, d, is_new in entries if is_new]
        existing_entries = [(p, d) for p, d, is_new in entries if not is_new]

        if existing_entries and new_entries:
            # 已有仓位 vs 新开仓方向相反 → 阻止新开仓
            for new_pair, new_dir in new_entries:
                for exist_pair, exist_dir in existing_entries:
                    if new_dir != exist_dir:
                        blocked.add(new_pair)
                        warnings.append(
                            f"  ⛔ {new_pair} blocked: {ticker} needs {new_dir}, "
                            f"but {exist_pair} already has {ticker} {exist_dir}"
                        )
        elif len(new_entries) >= 2:
            # Both are new signals with conflicting directions — let user decide
            pairs_str = ", ".join(f"{p}({d} {ticker})" for p, d in new_entries)
            warnings.append(
                f"  ⚠️  {ticker} direction conflict (both new signals): {pairs_str} — decide manually"
            )

    return blocked, warnings


def main():
    print()
    print("╔══════════════════════════════════════════════════════════════╗")
    print("║  KF Pair Trading  Daily Signal (每日信号)                    ║")
    print(f"║  {datetime.now().strftime('%Y-%m-%d %H:%M')}                                            ║")
    print(f"║  Margin/leg A = ${MARGIN_PER_LEG_A}                                        ║")
    print("╚══════════════════════════════════════════════════════════════╝")

    if not ENABLE_PAIR_SIGNALS and not ENABLE_BASKET_SIGNALS:
        print("  ⚠ 两个开关都关闭 (ENABLE_PAIR_SIGNALS / ENABLE_BASKET_SIGNALS), 无事可做")
        return

    mode = []
    if ENABLE_PAIR_SIGNALS:   mode.append("PAIR")
    if ENABLE_BASKET_SIGNALS: mode.append("BASKET")
    print(f"  Mode: {' + '.join(mode)}")

    # 1. 收集所有需要的ticker (pair + basket)
    all_tickers = set()
    if ENABLE_PAIR_SIGNALS:
        for p in PAIRS:
            all_tickers.add(p["A"])
            all_tickers.add(p["B"])
    if ENABLE_BASKET_SIGNALS:
        for b in BASKETS:
            all_tickers.update(b["tickers"])

    # 2. 拉价格 (返回日期对齐的DataFrame)
    prices_df = fetch_prices(list(all_tickers))
    if prices_df.empty:
        print("  ⚠ No price data retrieved, exiting")
        return

    # 3. Show last data date
    last_date = prices_df.index[-1]
    print(f"\n  Data as of: {last_date.strftime('%Y-%m-%d')}")

    # 4. 第一轮: 计算所有配对的信号
    results = []
    pair_iter = PAIRS if ENABLE_PAIR_SIGNALS else []
    for pair in pair_iter:
        a_key, b_key = pair["A"], pair["B"]

        if a_key not in prices_df.columns or b_key not in prices_df.columns:
            missing = a_key if a_key not in prices_df.columns else b_key
            results.append({"pair": pair, "skip": f"{missing} price data missing"})
            continue

        a_prices = prices_df[a_key].values.astype(float)
        b_prices = prices_df[b_key].values.astype(float)
        pp = get_pair_params(pair)
        n = len(a_prices)
        if n < pp["rw"] + 10:
            results.append({"pair": pair, "skip": f"insufficient data ({n}d), need {pp['rw']+10}d"})
            continue

        beta, P, spread, z = kalman_filter(a_prices, b_prices, rw=pp["rw"])

        # 健康度检测
        health = check_pair_health(a_prices, b_prices, spread, beta)
        health_status, health_detail, health_fails = format_health(health)

        # Beta range check
        curr_beta = beta[-1]
        if curr_beta < BETA_MIN or curr_beta > BETA_MAX:
            results.append({
                "pair": pair,
                "skip": f"beta={curr_beta:.3f} out of range [{BETA_MIN}, {BETA_MAX}]"
            })
            continue

        pos, entry_a, entry_b, entry_beta, cum_pnl, hold_days = run_position_tracker(
            a_prices, b_prices, beta, z,
            z_entry_up=pp["z_entry_up"], z_entry_dn=pp["z_entry_dn"],
            z_exit_up=pp["z_exit_up"], z_exit_dn=pp["z_exit_dn"],
            max_hold=pp["max_hold"],
        )

        i = len(pos) - 1
        curr_pos = pos[i]
        prev_pos = pos[i-1] if i > 0 else 0
        is_new_open = (prev_pos == 0 and curr_pos != 0)

        signal_text, _, curr_abs_beta = format_signal(
            pair, prices_df, beta, z, pos, entry_a, entry_b, entry_beta, cum_pnl, hold_days
        )

        results.append({
            "pair": pair,
            "skip": None,
            "signal_text": signal_text,
            "curr_pos": curr_pos,
            "curr_abs_beta": curr_abs_beta,
            "is_new_open": is_new_open,
            "health_status": health_status,
            "health_detail": health_detail,
            "health_fails": health_fails,
        })

    # 5. 第二轮: 检查ticker反向暴露
    active_results = [r for r in results if r.get("skip") is None]
    blocked, exposure_warnings = check_ticker_exposure(active_results)

    # 6. Output
    if ENABLE_PAIR_SIGNALS:
        print(f"\n{'='*57}")
        print(f"  Pair Signals (配对信号) — {len(PAIRS)} pairs")
        print(f"{'='*57}")

    active_trades = 0
    total_margin = 0.0
    for r in results:
        pair = r["pair"]
        if r.get("skip"):
            print(f"  ───────────────────────────────────────────────────────")
            print(f"  {pair['name']:<12} ⚠ {r['skip']} — skipped")
            continue

        pair_name = pair["name"]
        if pair_name in blocked:
            print(f"  ───────────────────────────────────────────────────────")
            print(f"  {pair['name']:<12} ⛔ Blocked: ticker directional conflict")
            continue

        print(r["signal_text"])
        print(f"  Health: {r['health_status']}")
        print(f"    {r['health_detail']}")

        if r["curr_pos"] != 0:
            active_trades += 1
            total_margin += MARGIN_PER_LEG_A + MARGIN_PER_LEG_A * r["curr_abs_beta"]

    # 7. Risk warnings
    if exposure_warnings:
        print(f"\n{'='*57}")
        print("  ⚠ Ticker Exposure Conflicts (方向冲突):")
        for w in exposure_warnings:
            print(w)
        print(f"{'='*57}")

    # 8. Pair summary
    if ENABLE_PAIR_SIGNALS:
        print(f"\n{'='*57}")
        print(f"  Summary (汇总): {active_trades}/{len(PAIRS)} pairs active")
        print(f"  Est. total margin: ~${total_margin:.2f}")
        print(f"{'='*57}")

    # 9. Basket signals (Cointegration)
    if ENABLE_BASKET_SIGNALS and BASKETS:
        print(f"\n{'='*57}")
        print(f"  Basket Signals (协整篮子) — {len(BASKETS)} baskets")
        print(f"{'='*57}")
        for b in BASKETS:
            snap, err = run_basket_signal(b, prices_df)
            if err:
                print(f"\n  {b['name']:<14}  ⚠ {err}")
                continue
            print(format_basket_signal(snap))
        print(f"\n{'='*57}")
    print()


if __name__ == "__main__":
    main()
