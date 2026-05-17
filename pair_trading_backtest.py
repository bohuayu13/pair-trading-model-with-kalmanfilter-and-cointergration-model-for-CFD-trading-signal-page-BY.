#!/usr/bin/env python3
"""
KF配对交易 回测脚本 — 与 pair_trading_KalmanFilter.py 搭配使用
用法: python pair_trading_backtest.py
"""

import sys
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
from collections import defaultdict
from datetime import datetime, timedelta

# 从信号文件导入核心函数 (pair: KF; basket: Johansen + 滚动 β)
from pair_trading_KalmanFilter import (
    kalman_filter,
    johansen_estimate, compute_rolling_zscore, rolling_beta_estimation,
    check_basket_health, format_basket_health,
)

# ╔══════════════════════════════════════════════════════════════╗
# ║  可调参数 — 在这里修改                                        ║
# ╚══════════════════════════════════════════════════════════════╝

# ── 回测开关 (选择跑哪个策略, 或一起跑) ──
ENABLE_PAIR_BACKTEST   = True  # Pair (KF) 回测
ENABLE_BASKET_BACKTEST = True  # Basket (协整) 回测

# ── 模型参数 (全局默认值, 可被per-pair覆盖) ──
RW         = 60               # Z-score滚动窗口
Z_ENTRY_UP = 2.0              # Z >= 2 → SHORT
Z_ENTRY_DN = -2.0             # Z <= -2 → LONG
Z_EXIT_UP  = 0.5              # Z <= 0.5 → 平SHORT
Z_EXIT_DN  = -0.5             # Z >= -0.5 → 平LONG
MAX_HOLD   = 3                # 最大持仓天数, 超过则以收盘价强制平仓

# ── KF参数 ──
KF_DELTA   = 0.0001           # 过程噪声 (beta变化速度)
KF_VE      = 0.001            # 观测噪声 (spread波动)
BETA_MIN   = 0.2              # beta合理范围下限
BETA_MAX   = 3.0              # beta合理范围上限
BETA_INIT  = 1.0
P_INIT     = 1.0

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

# ── 回测设置 ──
BACKTEST_PERIODS = [250, 500]  # 回测周期: 2年(~500天) 和 1年(~250天)
COMMISSION_PER_TRADE = 0.01   # 每笔交易总佣金 1% (2资产 × 开平各1次 × 0.25%)
LEVERAGE = 5                  # 杠杆倍数 (仅用于佣金净利计算)
WARMUP_BUFFER = 120           # 回测窗口前的额外缓冲天数 (KF/Z-score预热, 不参与交易)

# ── Monte Carlo bootstrap (A+B 方案: 集成 + 开关) ──
ENABLE_MC       = True        # 每个 pair 输出后跑 bootstrap MC (False = 跳过)
MC_N_BOOT       = 5000        # 重采样次数 (5-10笔交易 ~50ms)
MC_MIN_TRADES   = 5           # 少于此数不跑 MC (样本太小无信息量)
MC_SEED         = 42          # 结果可复现
                              # 保证同一日期在不同回测窗口里的beta/z值一致

# ╔══════════════════════════════════════════════════════════════╗
# ║  Cointegration Basket 参数 (可调)                             ║
# ╚══════════════════════════════════════════════════════════════╝

# ── Basket 列表 ──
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

# ── Basket 全局默认 ──
B_TRAIN_WINDOW   = 40
B_REBALANCE_FREQ = 20
B_RW             = 30
B_Z_ENTRY_UP     = 1.2
B_Z_ENTRY_DN     = -1.2
B_Z_EXIT_UP      = 0.0
B_Z_EXIT_DN      = 0.0
B_MAX_HOLD       = 15

# ── Basket 仓位 / 成本 ──
B_COMMISSION_PER_LEG = 0.0025 # 单腿单边佣金
B_LEVERAGE           = 5      # 杠杆 (仅净利)

# ── Basket β 稳定性 / 熔断 ──
B_BETA_COSINE_GATE = 0.50     # 开仓熔断: 最近 cosine < 此值 → 禁入场
B_BETA_NORM_MAX    = 10.0     # 单腿 β 绝对值上限
B_SINGLE_LEG_SHOCK = 0.08     # 单日 ±8% → 整 basket 平仓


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
# ║  数据拉取                                                     ║
# ╚══════════════════════════════════════════════════════════════╝

def fetch_ohlc(tickers, days=500):
    """拉取Open和Close价格, 返回 (close_df, open_df), 按日期内连接对齐"""
    import yfinance as yf
    import time
    end = datetime.now()
    start = end - timedelta(days=int(days * 1.5))

    unique_tickers = list(set(tickers))
    print(f"  Fetching: {', '.join(unique_tickers)} ...", flush=True)

    close_series = {}
    open_series = {}

    try:
        data = yf.download(unique_tickers, start=start, end=end, progress=False)
        for t in unique_tickers:
            try:
                if len(unique_tickers) == 1:
                    c = data["Close"].dropna()
                    o = data["Open"].dropna()
                else:
                    c = data["Close"][t].dropna()
                    o = data["Open"][t].dropna()
                if len(c) > 0:
                    close_series[t] = c
                    open_series[t] = o
            except Exception as e:
                print(f"  ⚠ {t} parse error: {e}")
    except Exception as e:
        print(f"  ⚠ Batch download failed: {e}")

    failed = [t for t in unique_tickers if t not in close_series]
    for t in failed:
        print(f"  ↳ Retry {t} ...", end=" ", flush=True)
        for attempt in range(3):
            try:
                time.sleep(1)
                d = yf.download(t, start=start, end=end, progress=False)
                c = d["Close"].dropna()
                o = d["Open"].dropna()
                if len(c) > 0:
                    close_series[t] = c
                    open_series[t] = o
                    print("✓")
                    break
            except Exception as e:
                if attempt == 2:
                    print(f"✗ {e}")
        else:
            print("✗")

    if not close_series:
        print("  Done: 0 success")
        return pd.DataFrame(), pd.DataFrame()

    close_df = pd.DataFrame(close_series).dropna().tail(days)
    open_df = pd.DataFrame(open_series).reindex(close_df.index).dropna()
    # Re-align after open dropna
    common = close_df.index.intersection(open_df.index)
    close_df = close_df.loc[common]
    open_df = open_df.loc[common]

    ok = len(close_df.columns)
    print(f"  Done: {ok}/{len(unique_tickers)} success ({len(close_df)} days)")
    return close_df, open_df


# ╔══════════════════════════════════════════════════════════════╗
# ║  回测核心                                                     ║
# ╚══════════════════════════════════════════════════════════════╝

def run_position_tracker_t1(close_a, close_b, open_a, open_b, beta, z,
                            z_entry_up=Z_ENTRY_UP, z_entry_dn=Z_ENTRY_DN,
                            z_exit_up=Z_EXIT_UP, z_exit_dn=Z_EXIT_DN,
                            max_hold=MAX_HOLD):
    """
    回测用仓位状态机 (T+1执行 + 最大持仓天数):
    - 信号基于z[i-1] (昨天收盘价算出)
    - 开仓成交价用open[i] (今天开盘价)
    - 信号平仓成交价用open[i] (今天开盘价)
    - 超过max_hold天强制平仓, 成交价用close[i] (当天收盘价)
    - 持仓期间mark-to-market用close[i] (收盘价)
    - 注意: 调用方需传入已预热的beta/z (不再做内部warmup跳过)
    """
    n = len(close_a)
    pos       = np.zeros(n)
    entry_a   = np.zeros(n)
    entry_b   = np.zeros(n)
    entry_beta= np.zeros(n)
    cum_pnl   = np.zeros(n)
    hold_days = np.zeros(n, dtype=int)

    for i in range(1, n):
        z_prev = z[i-1]  # 昨天的信号

        if pos[i-1] == 0:
            # 开仓: 基于昨天z, 今天开盘价成交
            if z_prev >= z_entry_up:
                pos[i] = -1
                entry_a[i] = open_a[i]
                entry_b[i] = open_b[i]
                entry_beta[i] = beta[i-1]
                hold_days[i] = 1
            elif z_prev <= z_entry_dn:
                pos[i] = 1
                entry_a[i] = open_a[i]
                entry_b[i] = open_b[i]
                entry_beta[i] = beta[i-1]
                hold_days[i] = 1
        else:
            entry_a[i] = entry_a[i-1]
            entry_b[i] = entry_b[i-1]
            entry_beta[i] = entry_beta[i-1]
            hold_days[i] = hold_days[i-1] + 1

            # 判断平仓条件
            normal_exit = (pos[i-1] == -1 and z_prev <= z_exit_up) or \
                          (pos[i-1] == 1 and z_prev >= z_exit_dn)
            forced_exit = hold_days[i] > max_hold

            if forced_exit and not normal_exit:
                # 强制平仓: 以当天收盘价成交
                cp = pos[i-1] * ((close_a[i] - entry_a[i]) / entry_a[i]
                                 - entry_beta[i] * (close_b[i] - entry_b[i]) / entry_b[i])
                cum_pnl[i] = cp
                pos[i] = 0
                hold_days[i] = 0
            elif normal_exit:
                # 信号平仓: 以今天开盘价成交
                cp = pos[i-1] * ((open_a[i] - entry_a[i]) / entry_a[i]
                                 - entry_beta[i] * (open_b[i] - entry_b[i]) / entry_b[i])
                cum_pnl[i] = cp
                pos[i] = 0
                hold_days[i] = 0
            else:
                # 持仓: 收盘价mark-to-market
                cp = pos[i-1] * ((close_a[i] - entry_a[i]) / entry_a[i]
                                 - entry_beta[i] * (close_b[i] - entry_b[i]) / entry_b[i])
                cum_pnl[i] = cp
                pos[i] = pos[i-1]

    return pos, entry_a, entry_b, entry_beta, cum_pnl


def extract_trades(pos, entry_a, entry_b, entry_beta, cum_pnl, dates):
    """
    从仓位数组提取每笔交易明细.
    返回 list of dict: entry_date, exit_date, direction, pnl, holding_days
    """
    trades = []
    n = len(pos)
    in_trade = False
    trade = {}

    for i in range(n):
        if not in_trade and pos[i] != 0:
            # 开仓
            in_trade = True
            trade = {
                "entry_idx": i,
                "entry_date": dates[i],
                "direction": int(pos[i]),
                "entry_a": entry_a[i],
                "entry_b": entry_b[i],
                "entry_beta": entry_beta[i],
            }
        elif in_trade and pos[i] == 0:
            # 平仓
            trade["exit_idx"] = i
            trade["exit_date"] = dates[i]
            trade["pnl"] = cum_pnl[i]
            trade["holding_days"] = i - trade["entry_idx"]
            trades.append(trade)
            in_trade = False

    # 未平仓的交易
    if in_trade:
        i = n - 1
        trade["exit_idx"] = i
        trade["exit_date"] = dates[i]
        trade["pnl"] = cum_pnl[i]
        trade["holding_days"] = i - trade["entry_idx"]
        trade["open"] = True
        trades.append(trade)

    return trades


def build_equity_curve(pos, cum_pnl, n):
    """
    构建权益曲线 (逐日 mark-to-market).
    - 持仓期间反映未实现PnL
    - 空仓期间权益不变
    返回: equity[], drawdown[], daily_pnl[]
    """
    equity = np.ones(n)
    daily_pnl = np.zeros(n)
    realized = 0.0  # 已实现PnL累计

    for i in range(1, n):
        prev_pos = pos[i-1]
        curr_pos = pos[i]

        if prev_pos != 0 and curr_pos == 0:
            # 平仓: 已实现PnL增加
            realized += cum_pnl[i]
            equity[i] = 1.0 + realized
        elif prev_pos == 0 and curr_pos != 0:
            # 新开仓: 当天无PnL
            equity[i] = 1.0 + realized
        elif curr_pos != 0:
            # 持仓中: 已实现 + 当前未实现
            equity[i] = 1.0 + realized + cum_pnl[i]
        else:
            # 空仓
            equity[i] = 1.0 + realized

        daily_pnl[i] = equity[i] - equity[i-1]

    # 回撤
    peak = np.maximum.accumulate(equity)
    drawdown = (equity - peak) / peak

    return equity, drawdown, daily_pnl


def calc_metrics(trades, equity, drawdown, daily_pnl, n_days):
    """计算回测指标, 与Excel Dashboard一致"""
    total_return = equity[-1] - 1.0
    max_dd = drawdown.min()

    # 交易统计
    closed_trades = [t for t in trades if not t.get("open")]
    n_trades = len(closed_trades)
    if n_trades == 0:
        return {
            "total_return": total_return, "max_dd": max_dd,
            "sortino": 0, "sharpe": 0, "win_rate": 0,
            "profit_factor": 0, "n_trades": 0,
            "avg_holding": 0, "commission_net": 0,
        }

    wins = [t for t in closed_trades if t["pnl"] > 0]
    losses = [t for t in closed_trades if t["pnl"] <= 0]
    avg_holding = np.mean([t["holding_days"] for t in closed_trades])

    win_rate = len(wins) / n_trades if n_trades > 0 else 0
    avg_win = np.mean([t["pnl"] for t in wins]) if wins else 0
    avg_loss = abs(np.mean([t["pnl"] for t in losses])) if losses else 0.0001
    profit_factor = avg_win / avg_loss if avg_loss > 0 else float("inf")

    # Sharpe & Sortino (年化, 基于每笔交易收益)
    trade_pnls = np.array([t["pnl"] for t in closed_trades])
    trading_days_per_year = 252
    trades_per_year = n_trades / (n_days / trading_days_per_year) if n_days > 0 else 0

    mean_pnl = np.mean(trade_pnls)
    std_pnl = np.std(trade_pnls, ddof=1) if n_trades > 1 else 0.0001

    sharpe = (mean_pnl / std_pnl) * np.sqrt(trades_per_year) if std_pnl > 0 else 0

    # Sortino: 只用下行标准差
    downside = trade_pnls[trade_pnls < 0]
    down_std = np.std(downside, ddof=1) if len(downside) > 1 else 0.0001
    sortino = (mean_pnl / down_std) * np.sqrt(trades_per_year) if down_std > 0 else 0

    # 佣金净利 (含杠杆)
    # 每笔交易佣金 = 1% (2资产 × 开平各1次 × 0.25%)
    total_commission = n_trades * COMMISSION_PER_TRADE
    commission_net = (total_return - total_commission) * LEVERAGE

    return {
        "total_return": total_return,
        "max_dd": max_dd,
        "sortino": sortino,
        "sharpe": sharpe,
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "n_trades": n_trades,
        "avg_holding": avg_holding,
        "commission_net": commission_net,
    }


# ╔══════════════════════════════════════════════════════════════╗
# ║  主程序                                                      ║
# ╚══════════════════════════════════════════════════════════════╝

def print_qtr_timing_analysis(trades):
    """季度时序 + 前半/后半 + 盈利集中度"""
    closed = [t for t in trades if not t.get("open", False)]
    if len(closed) < 2:
        print(f"    【季度时序】交易数 < 2, 跳过")
        return
    closed.sort(key=lambda t: t["exit_date"])

    quarterly = defaultdict(lambda: {"pnl": 0.0, "n": 0, "w": 0})
    for t in closed:
        dt = pd.Timestamp(t["exit_date"])
        q = f"{dt.year}Q{(dt.month-1)//3+1}"
        quarterly[q]["pnl"] += t["pnl"]
        quarterly[q]["n"] += 1
        if t["pnl"] > 0:
            quarterly[q]["w"] += 1

    print(f"\n    【季度时序】")
    print(f"    {'Qtr':<8} {'#Tr':>4} {'#Win':>5} {'win%':>6} {'pnl':>10} {'cum':>10}")
    cum = 0.0
    for q in sorted(quarterly.keys()):
        d = quarterly[q]
        cum += d["pnl"]
        wr = d["w"] / d["n"] * 100 if d["n"] > 0 else 0
        print(f"    {q:<8} {d['n']:>4} {d['w']:>5} {wr:>5.0f}% "
              f"{d['pnl']*100:>+9.2f}% {cum*100:>+9.2f}%")

    n = len(closed)
    half = n // 2
    if half >= 1:
        first = closed[:half]
        last = closed[half:]
        fp = sum(t["pnl"] for t in first)
        lp = sum(t["pnl"] for t in last)
        fw = sum(1 for t in first if t["pnl"] > 0) / max(len(first), 1) * 100
        lw = sum(1 for t in last if t["pnl"] > 0) / max(len(last), 1) * 100
        print(f"    前半 ({first[0]['entry_date'].date()}→{first[-1]['exit_date'].date()}) "
              f"{len(first)}笔: {fp*100:+.2f}% Win{fw:.0f}%")
        print(f"    后半 ({last[0]['entry_date'].date()}→{last[-1]['exit_date'].date()}) "
              f"{len(last)}笔: {lp*100:+.2f}% Win{lw:.0f}%")
        if fp != 0:
            print(f"    后半/前半 盈利比: {lp/fp:+.2f}x")

    pnls_sorted = sorted([t["pnl"] for t in closed], reverse=True)
    total = sum(pnls_sorted)
    if total != 0 and len(pnls_sorted) >= 3:
        top1 = pnls_sorted[0]
        top3 = sum(pnls_sorted[:3])
        min_pnl = min(pnls_sorted)
        print(f"    盈利集中度: 最大1笔 {top1*100:+.2f}% 占{top1/total*100:.0f}%  "
              f"最大3笔 {top3*100:+.2f}% 占{top3/total*100:.0f}%  "
              f"最大亏损笔 {min_pnl*100:+.2f}%")


def bootstrap_pair_mc(trades, n_boot=MC_N_BOOT, seed=MC_SEED):
    """Bootstrap Monte Carlo: 对单 pair 闭合交易有放回重采样 n_boot 次,
    输出 Net5x 分布 + P(正 EV). 逻辑:
      每次抽 n 笔(n=实际交易数), 计算 gross = sum(pnls),
      net = (gross - n * COMMISSION) * LEVERAGE.
    返回 dict(mean, p5, p50, p95, p_pos, p_over_50pp, n).
    假设: 交易近似 iid. 对均值回归 pair 基本成立.
    局限: n<20 时 CI 偏乐观, 且未来分布可能与过去不同.
    """
    closed = [t for t in trades if not t.get("open", False)]
    n = len(closed)
    if n < MC_MIN_TRADES:
        return {"n": n, "skipped": True}

    rng = np.random.default_rng(seed)
    pnls = np.array([t["pnl"] for t in closed])
    comm_total = n * COMMISSION_PER_TRADE

    nets = np.zeros(n_boot)
    for i in range(n_boot):
        sample = pnls[rng.integers(0, n, size=n)]
        nets[i] = (sample.sum() - comm_total) * LEVERAGE * 100  # pp

    return {
        "n": n, "skipped": False,
        "mean": float(nets.mean()),
        "std": float(nets.std()),
        "p5":  float(np.percentile(nets, 5)),
        "p50": float(np.percentile(nets, 50)),
        "p95": float(np.percentile(nets, 95)),
        "p_pos":       float((nets > 0).mean() * 100),
        "p_over_50pp": float((nets > 50).mean() * 100),
    }


def print_mc_analysis(trades):
    """输出单 pair 的 Bootstrap MC 结果"""
    r = bootstrap_pair_mc(trades)
    n = r["n"]
    if r.get("skipped"):
        print(f"\n    【Monte Carlo】样本 {n} 笔 < {MC_MIN_TRADES}, 跳过")
        return
    if n < 10:
        tier = "⚠ 样本少 (<10)"
    elif n < 20:
        tier = "○ 样本适中 (10-20)"
    else:
        tier = "✓ 样本充足 (≥20)"
    print(f"\n    【Monte Carlo bootstrap {MC_N_BOOT}x】  {tier}  n={n}")
    print(f"    Net5x 分布: mean {r['mean']:+.1f}pp  std {r['std']:.1f}")
    print(f"              5% {r['p5']:+.1f}  |  50% {r['p50']:+.1f}  |  95% {r['p95']:+.1f}")
    print(f"    P(Net5x > 0)    = {r['p_pos']:>5.1f}%")
    print(f"    P(Net5x > 50pp) = {r['p_over_50pp']:>5.1f}%")


# ╔══════════════════════════════════════════════════════════════╗
# ║  Basket 回测                                                  ║
# ╚══════════════════════════════════════════════════════════════╝

def position_tracker_basket_t1(close_df, open_df, beta_series, z,
                                train_window, rw, params,
                                beta_cosine_by_day):
    """Basket T+1 状态机. 返回 pos, entry_prices, entry_beta, cum_pnl, hold_days, exit_reason"""
    n = len(close_df)
    n_legs = close_df.shape[1]
    close = close_df.values
    open_ = open_df.values

    pos = np.zeros(n)
    entry_prices = np.zeros((n, n_legs))
    entry_beta = np.zeros((n, n_legs))
    cum_pnl = np.zeros(n)
    hold_days = np.zeros(n, dtype=int)
    exit_reason = np.full(n, "", dtype=object)
    n_beta_gated = 0

    warmup = max(train_window, rw)

    for i in range(1, n):
        if i <= warmup:
            continue
        z_prev = z[i - 1]
        beta_now = beta_series[i]
        if np.isnan(beta_now).any():
            continue

        if pos[i - 1] == 0:
            want_short = z_prev >= params["z_entry_up"]
            want_long  = z_prev <= params["z_entry_dn"]
            gated = (want_short or want_long) and beta_cosine_by_day[i] < B_BETA_COSINE_GATE
            if gated:
                n_beta_gated += 1
            if want_short and not gated:
                pos[i] = -1
                entry_prices[i] = open_[i]; entry_beta[i] = beta_now; hold_days[i] = 1
            elif want_long and not gated:
                pos[i] = 1
                entry_prices[i] = open_[i]; entry_beta[i] = beta_now; hold_days[i] = 1
        else:
            entry_prices[i] = entry_prices[i - 1]
            entry_beta[i] = entry_beta[i - 1]
            hold_days[i] = hold_days[i - 1] + 1

            daily_ret = (close[i] / close[i - 1]) - 1
            shock_leg = np.any(np.abs(daily_ret) >= B_SINGLE_LEG_SHOCK)

            normal_exit = (
                (pos[i - 1] == -1 and z_prev <= params["z_exit_up"]) or
                (pos[i - 1] == 1 and z_prev >= params["z_exit_dn"])
            )
            forced_exit = hold_days[i] > params["max_hold"]

            def basket_pnl(exit_px):
                leg_rets = (exit_px - entry_prices[i]) / entry_prices[i]
                return pos[i - 1] * float(np.dot(entry_beta[i], leg_rets))

            if shock_leg and not normal_exit:
                cum_pnl[i] = basket_pnl(close[i]); pos[i] = 0; hold_days[i] = 0
                exit_reason[i] = "leg_shock"
            elif forced_exit and not normal_exit:
                cum_pnl[i] = basket_pnl(close[i]); pos[i] = 0; hold_days[i] = 0
                exit_reason[i] = "max_hold"
            elif normal_exit:
                cum_pnl[i] = basket_pnl(open_[i]); pos[i] = 0; hold_days[i] = 0
                exit_reason[i] = "signal"
            else:
                cum_pnl[i] = basket_pnl(close[i]); pos[i] = pos[i - 1]

    return pos, entry_prices, entry_beta, cum_pnl, hold_days, exit_reason, n_beta_gated


def extract_basket_trades(pos, entry_prices, entry_beta, cum_pnl, exit_reason, dates):
    trades = []
    n = len(pos); in_tr = False; tr = {}
    for i in range(n):
        if not in_tr and pos[i] != 0:
            in_tr = True
            tr = {"entry_idx": i, "entry_date": dates[i], "direction": int(pos[i]),
                  "entry_prices": entry_prices[i].copy(), "entry_beta": entry_beta[i].copy()}
        elif in_tr and pos[i] == 0:
            tr["exit_idx"] = i; tr["exit_date"] = dates[i]; tr["pnl"] = cum_pnl[i]
            tr["holding_days"] = i - tr["entry_idx"]; tr["exit_reason"] = exit_reason[i]
            trades.append(tr); in_tr = False
    if in_tr:
        i = n - 1
        tr["exit_idx"] = i; tr["exit_date"] = dates[i]; tr["pnl"] = cum_pnl[i]
        tr["holding_days"] = i - tr["entry_idx"]; tr["exit_reason"] = "open"
        tr["open"] = True
        trades.append(tr)
    return trades


def calc_basket_metrics(trades, equity, drawdown, n_days, n_legs):
    total_ret = equity[-1] - 1.0
    max_dd = drawdown.min()
    closed = [t for t in trades if not t.get("open")]
    n_tr = len(closed)
    if n_tr == 0:
        return {"total_return": total_ret, "max_dd": max_dd, "sortino": 0, "sharpe": 0,
                "win_rate": 0, "profit_factor": 0, "n_trades": 0, "avg_holding": 0,
                "commission_net": 0, "n_signal_exit": 0, "n_max_hold": 0, "n_leg_shock": 0}
    wins = [t for t in closed if t["pnl"] > 0]
    losses = [t for t in closed if t["pnl"] <= 0]
    avg_hold = np.mean([t["holding_days"] for t in closed])
    win_rate = len(wins) / n_tr
    avg_w = np.mean([t["pnl"] for t in wins]) if wins else 0
    avg_l = abs(np.mean([t["pnl"] for t in losses])) if losses else 1e-8
    pf = avg_w / avg_l if avg_l > 0 else float("inf")
    pnls = np.array([t["pnl"] for t in closed])
    tpy = n_tr / (n_days / 252) if n_days > 0 else 0
    mean_p = np.mean(pnls)
    sharpe = (mean_p / np.std(pnls, ddof=1)) * np.sqrt(tpy) if n_tr >= 3 and np.std(pnls, ddof=1) > 1e-4 else 0
    down = pnls[pnls < 0]
    sortino = (mean_p / np.std(down, ddof=1)) * np.sqrt(tpy) if len(down) >= 2 and np.std(down, ddof=1) > 1e-4 else 0
    per_rt = n_legs * 2 * B_COMMISSION_PER_LEG
    total_commission = n_tr * per_rt
    commission_net = (total_ret - total_commission) * B_LEVERAGE
    n_sig = sum(1 for t in closed if t.get("exit_reason") == "signal")
    n_mh  = sum(1 for t in closed if t.get("exit_reason") == "max_hold")
    n_sh  = sum(1 for t in closed if t.get("exit_reason") == "leg_shock")
    return {"total_return": total_ret, "max_dd": max_dd, "sortino": sortino, "sharpe": sharpe,
            "win_rate": win_rate, "profit_factor": pf, "n_trades": n_tr, "avg_holding": avg_hold,
            "commission_net": commission_net, "n_signal_exit": n_sig,
            "n_max_hold": n_mh, "n_leg_shock": n_sh}


def bootstrap_basket_mc(trades, n_legs, n_boot=MC_N_BOOT, seed=MC_SEED):
    """Bootstrap MC for basket: commission = n_legs × 2 × B_COMMISSION_PER_LEG per trade"""
    closed = [t for t in trades if not t.get("open", False)]
    n = len(closed)
    if n < MC_MIN_TRADES:
        return {"n": n, "skipped": True}
    rng = np.random.default_rng(seed)
    pnls = np.array([t["pnl"] for t in closed])
    per_rt_comm = n_legs * 2 * B_COMMISSION_PER_LEG
    comm_total = n * per_rt_comm
    nets = np.zeros(n_boot)
    for i in range(n_boot):
        sample = pnls[rng.integers(0, n, size=n)]
        nets[i] = (sample.sum() - comm_total) * B_LEVERAGE * 100
    return {"n": n, "skipped": False,
            "mean": float(nets.mean()), "std": float(nets.std()),
            "p5": float(np.percentile(nets, 5)),
            "p50": float(np.percentile(nets, 50)),
            "p95": float(np.percentile(nets, 95)),
            "p_pos": float((nets > 0).mean() * 100),
            "p_over_50pp": float((nets > 50).mean() * 100)}


def print_basket_mc_analysis(trades, n_legs):
    r = bootstrap_basket_mc(trades, n_legs)
    n = r["n"]
    if r.get("skipped"):
        print(f"\n    【Monte Carlo】样本 {n} 笔 < {MC_MIN_TRADES}, 跳过")
        return
    tier = "⚠ 样本少 (<10)" if n < 10 else ("○ 样本适中 (10-20)" if n < 20 else "✓ 样本充足 (≥20)")
    print(f"\n    【Monte Carlo bootstrap {MC_N_BOOT}x】  {tier}  n={n}  (basket {n_legs}-leg)")
    print(f"    Net5x 分布: mean {r['mean']:+.1f}pp  std {r['std']:.1f}")
    print(f"              5% {r['p5']:+.1f}  |  50% {r['p50']:+.1f}  |  95% {r['p95']:+.1f}")
    print(f"    P(Net5x > 0)    = {r['p_pos']:>5.1f}%")
    print(f"    P(Net5x > 50pp) = {r['p_over_50pp']:>5.1f}%")


def run_basket_backtest(basket, close_df, open_df, period_days):
    """单 basket 回测. 返回 (metrics, trades, n_legs) 或 (None, [], 0)"""
    name = basket["name"]
    tickers = basket["tickers"]
    params = get_basket_params(basket)

    missing = [t for t in tickers if t not in close_df.columns]
    if missing:
        print(f"\n  {name}: ⚠ missing {missing}, skipped")
        return None, [], 0

    # 注: basket 只用 period_days 的数据估 β (匹配 cointegration_basket.py)
    # 不使用 WARMUP_BUFFER — β 估计是 end-anchored 滚动, 额外数据会改变 sign chain 的锚点,
    # 导致 trade direction 翻转
    n_all = len(close_df)
    start_idx_raw = max(0, n_all - period_days)
    full_c = close_df[tickers].iloc[start_idx_raw:]
    full_o = open_df[tickers].iloc[start_idx_raw:]
    full_log = np.log(full_c)
    n_full = len(full_c)

    # 1. 在 period 数据上估 β (end-anchored 日历)
    beta_series_full, beta_history_full = rolling_beta_estimation(
        full_log, params["train_window"], params["rebalance_freq"])

    # 2. period 内的所有日期都参与 (已切片过)
    c_df = full_c
    o_df = full_o
    n = n_full
    log_prices_df = full_log
    beta_series = beta_series_full.copy()
    beta_history = beta_history_full

    if n < 50 or not beta_history:
        print(f"\n  {name}: ⚠ period too short or β failed, skipped")
        return None, [], 0

    # 3. β 量级过滤
    n_bad = 0
    for i in range(n):
        if np.isnan(beta_series[i]).any(): continue
        if np.max(np.abs(beta_series[i])) > B_BETA_NORM_MAX:
            beta_series[i] = np.nan; n_bad += 1
    if n_bad > 0:
        print(f"  ⚠ {name}: {n_bad} days had β out of range (|β|>{B_BETA_NORM_MAX}), suspended")

    # 4. spread + z
    sp_full = np.zeros(n)
    for i in range(n):
        if not np.isnan(beta_series[i]).any():
            sp_full[i] = float(np.dot(log_prices_df.values[i], beta_series[i]))
    z_all = compute_rolling_zscore(sp_full, params["rw"])
    spread = sp_full
    z = z_all

    # 5. β cosine by day
    cos_by_day = np.ones(n)
    cur_cos = 1.0; ptr = 0
    for i in range(n):
        while ptr < len(beta_history) and beta_history[ptr]["date_idx"] <= i:
            cur_cos = beta_history[ptr]["cosine_vs_prev"]; ptr += 1
        cos_by_day[i] = cur_cos

    # 6. 仓位追踪
    pos, entry_px, entry_b, cum_pnl, hold_days, exit_reason, n_gated = position_tracker_basket_t1(
        c_df, o_df, beta_series, z,
        train_window=params["train_window"], rw=params["rw"],
        params=params, beta_cosine_by_day=cos_by_day)

    trades = extract_basket_trades(pos, entry_px, entry_b, cum_pnl, exit_reason,
                                    c_df.index.tolist())
    # equity
    equity = np.ones(n); realized = 0.0
    for i in range(1, n):
        if pos[i-1] != 0 and pos[i] == 0:
            realized += cum_pnl[i]; equity[i] = 1.0 + realized
        elif pos[i] != 0:
            equity[i] = 1.0 + realized + cum_pnl[i]
        else:
            equity[i] = 1.0 + realized
    peak = np.maximum.accumulate(equity)
    drawdown = (equity - peak) / peak

    n_legs = len(tickers)
    metrics = calc_basket_metrics(trades, equity, drawdown, n, n_legs)
    metrics["name"] = name
    metrics["n_beta_gated"] = n_gated
    metrics["n_legs"] = n_legs

    # 7. 打印交易日志
    print(f"\n  {'─'*58}")
    tag = f"E±{params['z_entry_up']}/X±{params['z_exit_up']}/MH{params['max_hold']}/RB{params['rebalance_freq']}d"
    print(f"  {name}  [{tag}]   legs={'/'.join(tickers)}")
    print(f"  {'─'*58}")
    print(f"    {'Entry':<12} {'Exit':<12} {'Dir':<5} {'Days':>4}  {'PnL':>8}  Reason")
    closed = [t for t in trades if not t.get("open")]
    for t in closed:
        d = "SHORT" if t["direction"] == -1 else "LONG"
        print(f"    {t['entry_date'].strftime('%Y-%m-%d'):<12} "
              f"{t['exit_date'].strftime('%Y-%m-%d'):<12} "
              f"{d:<5} {t['holding_days']:>4}  "
              f"{t['pnl']*100:>+7.2f}%  {t.get('exit_reason','')}")
    open_t = [t for t in trades if t.get("open")]
    for t in open_t:
        d = "SHORT" if t["direction"] == -1 else "LONG"
        print(f"    {t['entry_date'].strftime('%Y-%m-%d'):<12} "
              f"{'(open)':>12} {d:<5} {t['holding_days']:>4}  "
              f"{t['pnl']*100:>+7.2f}%  open")

    # 8. 季度时序 + MC
    print_qtr_timing_analysis(trades)
    if ENABLE_MC:
        print_basket_mc_analysis(trades, n_legs)

    # 9. 健康度
    health = check_basket_health(spread, beta_history, log_prices_df, params["rw"])
    status, detail, _ = format_basket_health(health)
    print(f"\n  Health: {status}")
    print(f"    {detail}")

    return metrics, trades, n_legs


def run_backtest_period(pairs, close_df, open_df, kf_cache, period_days, period_label):
    """
    运行单个回测周期, 返回 all_metrics.
    kf_cache: pair_name → {"beta":[], "spread":[], "z":[]}  — 基于完整数据预计算
    """
    # 截取最近 period_days 天作为回测窗口 (缓冲期在窗口之前, 不参与交易)
    total_n = len(close_df)
    if total_n > period_days:
        c_df = close_df.iloc[-period_days:]
        o_df = open_df.loc[c_df.index]
    else:
        c_df = close_df
        o_df = open_df

    start_idx = total_n - len(c_df)  # 回测窗口在完整数据里的起始索引
    buffer_days = start_idx           # 缓冲期实际天数

    last_date = c_df.index[-1]
    first_date = c_df.index[0]
    print(f"\n  Data: {first_date.strftime('%Y-%m-%d')} ~ {last_date.strftime('%Y-%m-%d')} "
          f"({len(c_df)} days, buffer={buffer_days}d)")

    all_metrics = []
    for pair in pairs:
        a_key, b_key = pair["A"], pair["B"]
        pp = get_pair_params(pair)

        if a_key not in c_df.columns or b_key not in c_df.columns:
            print(f"\n  {pair['name']}: ⚠ Missing data, skipped")
            continue
        if pair["name"] not in kf_cache:
            print(f"\n  {pair['name']}: ⚠ KF not precomputed, skipped")
            continue

        # 从预计算的完整KF序列里切出回测窗口对应的部分
        kf = kf_cache[pair["name"]]
        beta   = kf["beta"][start_idx:]
        z      = kf["z"][start_idx:]

        close_a = c_df[a_key].values.astype(float)
        close_b = c_df[b_key].values.astype(float)
        open_a = o_df[a_key].values.astype(float)
        open_b = o_df[b_key].values.astype(float)
        dates = c_df.index.tolist()
        n = len(close_a)

        rw = pp["rw"]
        if n < 10:
            print(f"\n  {pair['name']}: ⚠ Insufficient data ({n} days), skipped")
            continue

        pos, entry_a, entry_b, entry_beta, cum_pnl = run_position_tracker_t1(
            close_a, close_b, open_a, open_b, beta, z,
            z_entry_up=pp["z_entry_up"], z_entry_dn=pp["z_entry_dn"],
            z_exit_up=pp["z_exit_up"], z_exit_dn=pp["z_exit_dn"],
            max_hold=pp["max_hold"],
        )

        trades = extract_trades(pos, entry_a, entry_b, entry_beta, cum_pnl, dates)
        equity, drawdown, daily_pnl = build_equity_curve(pos, cum_pnl, n)
        metrics = calc_metrics(trades, equity, drawdown, daily_pnl, n)
        metrics["name"] = pair["name"]
        metrics["beta_final"] = beta[-1]
        all_metrics.append(metrics)

        # 交易明细: 只输出单次盈亏率
        print(f"\n  {'─'*58}")
        params_tag = f"E±{pp['z_entry_up']}/X±{pp['z_exit_up']}/RW{rw}/MH{pp['max_hold']}"
        print(f"  {pair['name']}  (beta={beta[-1]:.3f})  [{params_tag}]")
        print(f"  {'─'*58}")
        print(f"    {'Entry':<12} {'Exit':<12} {'Dir':<6} {'Days':>4}  {'PnL':>8}")
        print(f"    {'─'*12} {'─'*12} {'─'*6} {'─'*4}  {'─'*8}")
        closed = [t for t in trades if not t.get("open")]
        for t in closed:
            d = "SHORT" if t["direction"] == -1 else "LONG"
            print(f"    {t['entry_date'].strftime('%Y-%m-%d'):<12} "
                  f"{t['exit_date'].strftime('%Y-%m-%d'):<12} "
                  f"{d:<6} {t['holding_days']:>4}  "
                  f"{t['pnl']*100:>+7.2f}%")

        open_trades = [t for t in trades if t.get("open")]
        if open_trades:
            t = open_trades[0]
            d = "SHORT" if t["direction"] == -1 else "LONG"
            print(f"    {t['entry_date'].strftime('%Y-%m-%d'):<12} "
                  f"{'(open)':>12} "
                  f"{d:<6} {t['holding_days']:>4}  "
                  f"{t['pnl']*100:>+7.2f}%")

        print_qtr_timing_analysis(trades)

        if ENABLE_MC:
            print_mc_analysis(trades)

    return all_metrics


def print_dashboard(all_metrics, period_label, basket_metrics=None):
    """输出Dashboard. basket_metrics 可选, 若提供则追加 basket 行"""
    if not all_metrics and not basket_metrics:
        print(f"\n  No valid backtest results for {period_label}")
        return

    hdr = f"  Name           Return%   MaxDD%  Sortino  Sharpe  WinRate  P/L Ratio  Trades  AvgHold  NetP(Lev)"
    sub = f"  (配对/篮子)    (总收益)  (回撤)                  (胜率)   (盈亏比)    (交易)  (持仓天) (佣金净利)"
    sep = "  " + "─" * (len(hdr) - 2)

    print(f"\n{'=' * len(hdr)}")
    print(f"  Dashboard — {period_label}")
    print(f"{'=' * len(hdr)}")
    print(hdr)
    print(sub)
    print(sep)

    def _row(m):
        wr = f"{m['win_rate']*100:.0f}%"
        cn = f"{m['commission_net']*100:.2f}%"
        print(f"  {m['name']:<13}"
              f" {m['total_return']*100:>9.2f}"
              f" {m['max_dd']*100:>8.2f}"
              f" {m['sortino']:>8.2f}"
              f" {m['sharpe']:>7.2f}"
              f" {wr:>8}"
              f" {m['profit_factor']:>10.2f}"
              f" {m['n_trades']:>7}"
              f" {m['avg_holding']:>8.1f}"
              f" {cn:>10}")

    for m in all_metrics:
        _row(m)

    if basket_metrics:
        print(sep)
        print(f"  ── Cointegration baskets ──")
        for m in basket_metrics:
            _row(m)
            print(f"    └─ exits: signal={m['n_signal_exit']} max_hold={m['n_max_hold']} "
                  f"leg_shock={m['n_leg_shock']} | β_gated={m.get('n_beta_gated', 0)} "
                  f"| {m['n_legs']}-leg")

    print(f"{'=' * len(hdr)}")
    print(f"  Return/MaxDD/Sortino/Sharpe = unleveraged raw return")
    print(f"  Pair NetP(Lev)   = (Return - {COMMISSION_PER_TRADE*100:.0f}%·N) × {LEVERAGE}x")
    print(f"  Basket NetP(Lev) = (Return - {B_COMMISSION_PER_LEG*100:.2f}%·legs·2·N) × {B_LEVERAGE}x")


def main():
    print()
    print("╔══════════════════════════════════════════════════════════════╗")
    print("║  KF Pair Trading Backtest                                   ║")
    print(f"║  Periods: {', '.join(str(d)+'d' for d in BACKTEST_PERIODS)}  |  Leverage: {LEVERAGE}x                       ║")
    print("╠══════════════════════════════════════════════════════════════╣")
    mode = []
    if ENABLE_PAIR_BACKTEST:   mode.append("PAIR")
    if ENABLE_BASKET_BACKTEST: mode.append("BASKET")
    mode_str = " + ".join(mode) if mode else "NONE"
    print(f"║  Mode: {mode_str:<54}║")
    if ENABLE_PAIR_BACKTEST:
        print("║  Pairs:                                                     ║")
        for p in PAIRS:
            pp = get_pair_params(p)
            tag = f"E±{pp['z_entry_up']}/X±{pp['z_exit_up']}/RW{pp['rw']}/MH{pp['max_hold']}"
            line = f"    {p['name']:<12}  {p['A']:<6} / {p['B']:<6}  {tag}"
            print(f"║  {line:<57}║")
    if ENABLE_BASKET_BACKTEST and BASKETS:
        print("║  Baskets:                                                   ║")
        for b in BASKETS:
            bp = get_basket_params(b)
            tag = f"E±{bp['z_entry_up']}/X±{bp['z_exit_up']}/TW{bp['train_window']}/RB{bp['rebalance_freq']}/MH{bp['max_hold']}"
            legs = "/".join(b["tickers"])
            line = f"    {b['name']:<14}  {legs:<20}  {tag}"
            print(f"║  {line:<57}║")
    print("╚══════════════════════════════════════════════════════════════╝")

    if not ENABLE_PAIR_BACKTEST and not ENABLE_BASKET_BACKTEST:
        print("  ⚠ 两个开关都关闭 (ENABLE_PAIR_BACKTEST / ENABLE_BASKET_BACKTEST), 无事可做")
        return

    # 1. Fetch prices — 最长回测期 + 缓冲期 (缓冲用来预热KF/Z-score)
    max_days = max(BACKTEST_PERIODS)
    total_fetch = max_days + WARMUP_BUFFER
    all_tickers = set()
    if ENABLE_PAIR_BACKTEST:
        for p in PAIRS:
            all_tickers.add(p["A"])
            all_tickers.add(p["B"])
    if ENABLE_BASKET_BACKTEST:
        for b in BASKETS:
            all_tickers.update(b["tickers"])

    close_df, open_df = fetch_ohlc(list(all_tickers), days=total_fetch)
    if close_df.empty:
        print("  ⚠ No price data available, exiting")
        return

    total_n = len(close_df)
    print(f"  Fetched {total_n} days (requested {total_fetch}: {max_days} backtest + {WARMUP_BUFFER} buffer)")
    if total_n < max_days + 30:
        print(f"  ⚠ Buffer < 30 days — 最长回测期可能缺少足够预热数据, beta/z前期不稳定")

    # 2. 预计算KF — 每个配对在完整数据上只跑一次
    kf_cache = {}
    if ENABLE_PAIR_BACKTEST:
        print(f"\n  Pre-computing Kalman filter for {len(PAIRS)} pairs ...")
        for pair in PAIRS:
            a_key, b_key = pair["A"], pair["B"]
            if a_key not in close_df.columns or b_key not in close_df.columns:
                continue
            pp = get_pair_params(pair)
            close_a = close_df[a_key].values.astype(float)
            close_b = close_df[b_key].values.astype(float)
            if len(close_a) < pp["rw"] + 10:
                continue
            beta, _P, spread, z = kalman_filter(close_a, close_b, rw=pp["rw"])
            kf_cache[pair["name"]] = {"beta": beta, "spread": spread, "z": z}
        print(f"  KF cache ready for {len(kf_cache)} pairs")

    # 3. 对每个回测周期分别运行 (共享同一份KF缓存)
    for period_days in BACKTEST_PERIODS:
        years = period_days / 250
        period_label = f"{years:.0f}yr ({period_days}d)"
        print(f"\n\n{'#' * 70}")
        print(f"  Backtest Period (回测周期): {period_label}")
        print(f"{'#' * 70}")

        all_metrics = []
        if ENABLE_PAIR_BACKTEST:
            all_metrics = run_backtest_period(PAIRS, close_df, open_df, kf_cache, period_days, period_label)

        basket_metrics = []
        if ENABLE_BASKET_BACKTEST and BASKETS:
            print(f"\n  {'═'*66}")
            print(f"  Cointegration Baskets — {period_label}")
            print(f"  {'═'*66}")
            for b in BASKETS:
                m, _trades, _n_legs = run_basket_backtest(b, close_df, open_df, period_days)
                if m is not None:
                    basket_metrics.append(m)

        print_dashboard(all_metrics, period_label, basket_metrics=basket_metrics)

    print()


if __name__ == "__main__":
    main()
