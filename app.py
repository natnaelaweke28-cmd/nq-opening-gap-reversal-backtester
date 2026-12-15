"""Streamlit dashboard for the NQ/MNQ opening gap reversal backtester."""

from __future__ import annotations

from datetime import time
from io import BytesIO

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from backtester import (
    BacktestConfig,
    chronological_splits,
    load_bars,
    performance_tables,
    run_backtest,
    sensitivity_analysis,
    summarize_trades,
)


st.set_page_config(page_title="NQ/MNQ Gap Reversal Backtest", layout="wide")
st.title("NQ/MNQ Opening Gap Reversal Backtester")
st.caption("Research tool only. Futures trading involves substantial risk; historical results do not predict future performance.")

uploaded = st.sidebar.file_uploader("Upload 1-minute OHLCV CSV", type="csv")
if uploaded is None:
    st.info("Upload a CSV with timestamp, open, high, low, close, and volume columns to begin.")
    st.stop()

try:
    bars = load_bars(uploaded)
except (ValueError, pd.errors.ParserError) as error:
    st.error(str(error))
    st.stop()

available_dates = sorted(bars["timestamp"].dt.date.unique())
if not available_dates:
    st.error("The uploaded file contains no bars.")
    st.stop()

date_range = st.sidebar.date_input(
    "Testing date range",
    value=(available_dates[0], available_dates[-1]),
    min_value=available_dates[0],
    max_value=available_dates[-1],
)
if isinstance(date_range, tuple) and len(date_range) == 2:
    start_date, end_date = date_range
else:
    start_date = end_date = date_range

instrument = st.sidebar.selectbox("Instrument", ("NQ", "MNQ"))
session_open = st.sidebar.time_input("Session open (New York)", value=time(9, 30))
session_close = st.sidebar.time_input("Session close (New York)", value=time(16, 0))
swing_width = st.sidebar.slider("Pivot sensitivity (left/right bars)", 1, 10, 2)
stop_buffer = st.sidebar.number_input("Stop buffer (ticks)", min_value=0, value=0, step=1)
contracts = st.sidebar.number_input("Contracts", min_value=1, value=1, step=1)
commission = st.sidebar.number_input(
    "Commission per contract, per side ($)", min_value=0.0, value=2.50, step=0.25
)
slippage = st.sidebar.number_input("Slippage (ticks per fill)", min_value=0, value=1, step=1)
run = st.sidebar.button("Run backtest", type="primary")

if not run:
    st.write(f"Loaded **{len(bars):,}** bars across **{len(available_dates):,}** calendar dates.")
    st.caption("Naive timestamps are interpreted as America/New_York. DST-ambiguous timestamps are rejected.")
    st.stop()

try:
    config = BacktestConfig(
        instrument=instrument,
        session_open=session_open,
        session_close=session_close,
        swing_left=int(swing_width),
        swing_right=int(swing_width),
        stop_buffer_ticks=int(stop_buffer),
        contracts=int(contracts),
        commission_per_side=float(commission),
        slippage_ticks=int(slippage),
    )
    trades, diagnostics = run_backtest(bars, config, start_date, end_date)
except ValueError as error:
    st.error(str(error))
    st.stop()

stats = summarize_trades(trades)
st.subheader("Performance")
columns = st.columns(4)
headline = [
    ("Trades", f"{stats['total_trades']}"),
    ("Win rate", f"{stats['win_rate']:.1%}"),
    ("Net P&L", f"${stats['net_profit']:,.2f}"),
    ("Profit factor", f"{stats['profit_factor']:.2f}" if pd.notna(stats["profit_factor"]) else "N/A"),
    ("Gross profit", f"${stats['gross_profit']:,.2f}"),
    ("Gross loss", f"${stats['gross_loss']:,.2f}"),
    ("Expectancy / trade", f"${stats['expectancy']:,.2f}"),
    ("Max drawdown", f"${stats['max_drawdown']:,.2f}"),
    ("Avg winning trade", f"${stats['average_winner']:,.2f}" if pd.notna(stats["average_winner"]) else "N/A"),
    ("Avg losing trade", f"${stats['average_loser']:,.2f}" if pd.notna(stats["average_loser"]) else "N/A"),
    ("Avg planned R:R", f"{stats['average_risk_reward']:.2f}" if pd.notna(stats["average_risk_reward"]) else "N/A"),
    ("Avg gap", f"{stats['average_gap_size_points']:.2f} points" if pd.notna(stats["average_gap_size_points"]) else "N/A"),
    ("Consecutive wins", f"{stats['consecutive_wins']}"),
    ("Consecutive losses", f"{stats['consecutive_losses']}"),
]
for index, (label, value) in enumerate(headline):
    with columns[index % 4]:
        st.metric(label, value)

if trades.empty:
    st.warning("No trades met all setup conditions in the selected date range.")
else:
    trades = trades.sort_values("entry_time").reset_index(drop=True)
    trades["equity"] = trades["net_pnl"].cumsum()
    trades["drawdown"] = trades["equity"] - trades["equity"].cummax().clip(lower=0)

    left, right = st.columns(2)
    with left:
        fig, ax = plt.subplots(figsize=(8, 3.5))
        ax.plot(trades["exit_time"], trades["equity"], color="#1769aa")
        ax.set_title("Equity curve")
        ax.set_ylabel("Cumulative net P&L ($)")
        ax.grid(alpha=0.25)
        st.pyplot(fig)
        plt.close(fig)
    with right:
        fig, ax = plt.subplots(figsize=(8, 3.5))
        ax.fill_between(trades["exit_time"], trades["drawdown"], 0, color="#c62828", alpha=0.55)
        ax.set_title("Drawdown")
        ax.set_ylabel("Drawdown ($)")
        ax.grid(alpha=0.25)
        st.pyplot(fig)
        plt.close(fig)

    tables = performance_tables(trades)
    left, right = st.columns(2)
    with left:
        monthly = tables["by_month"]
        fig, ax = plt.subplots(figsize=(8, 3.5))
        ax.bar(monthly["month"].astype(str), monthly["net_profit"], color="#1769aa")
        ax.set_title("Monthly net performance")
        ax.set_ylabel("Net P&L ($)")
        ax.tick_params(axis="x", rotation=45)
        ax.grid(axis="y", alpha=0.25)
        st.pyplot(fig)
        plt.close(fig)
    with right:
        fig, ax = plt.subplots(figsize=(8, 3.5))
        ax.hist(trades["net_pnl"], bins=min(20, max(5, len(trades))), color="#607d8b", edgecolor="white")
        ax.set_title("Trade P&L distribution")
        ax.set_xlabel("Net P&L ($)")
        ax.set_ylabel("Trades")
        ax.grid(axis="y", alpha=0.25)
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Trade entry and exit")
    chart_bars = bars[
        bars["timestamp"].dt.date.between(start_date, end_date)
    ].copy()
    if not chart_bars.empty:
        selected_trade = st.selectbox(
            "Select a trade",
            trades.index,
            format_func=lambda index: (
                f"{trades.loc[index, 'date']} {trades.loc[index, 'side'].upper()} — "
                f"${trades.loc[index, 'net_pnl']:,.2f}"
            ),
        )
        selected = trades.loc[selected_trade]
        chart_day = chart_bars[chart_bars["timestamp"].dt.date == selected["date"]]
        fig, ax = plt.subplots(figsize=(12, 4))
        ax.plot(chart_day["timestamp"], chart_day["close"], linewidth=1, color="#455a64")
        ax.scatter(selected["entry_time"], selected["entry_price"], marker="^" if selected["side"] == "long" else "v", color="#2e7d32", label="Entry", zorder=3)
        ax.scatter(selected["exit_time"], selected["exit_price"], marker="x", color="#c62828", label="Exit", zorder=3)
        ax.axhline(selected["stop_price"], color="#c62828", linestyle="--", linewidth=0.8, label="Stop")
        ax.axhline(selected["target_price"], color="#2e7d32", linestyle="--", linewidth=0.8, label="Previous-day target")
        ax.set_title(f"{selected['date']} — {selected['side'].upper()} ({selected['exit_reason']})")
        ax.set_ylabel("Price")
        ax.legend()
        ax.grid(alpha=0.2)
        fig.autofmt_xdate()
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Long/short, weekday, month, and gap-size performance")
    for label, key in [
        ("By side", "by_side"),
        ("By weekday", "by_weekday"),
        ("By month", "by_month"),
        ("By gap size (points)", "by_gap_size"),
    ]:
        st.markdown(f"**{label}**")
        st.dataframe(tables[key], use_container_width=True, hide_index=True)

    st.subheader("Chronological evaluation")
    session_mask = (bars["timestamp"].dt.time >= session_open) & (bars["timestamp"].dt.time < session_close)
    selected_sessions = sorted(
        day
        for day in bars.loc[session_mask, "timestamp"].dt.date.unique()
        if start_date <= day <= end_date
    )
    splits = chronological_splits(trades, selected_sessions)
    if splits["split_date"] is None:
        st.caption("At least two session dates are needed for a chronological split.")
    else:
        in_stats = summarize_trades(splits["in_sample"])
        out_stats = summarize_trades(splits["out_of_sample"])
        st.write(
            f"Fixed 70/30 chronological split at **{splits['split_date']}** "
            "(no parameter fitting or optimization is performed)."
        )
        st.dataframe(
            pd.DataFrame(
                [
                    {"period": "In-sample", **in_stats},
                    {"period": "Out-of-sample", **out_stats},
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )
        walk_forward_rows = [
            {"test_start": fold["start"], "test_end": fold["end"], **fold["statistics"]}
            for fold in splits["walk_forward"]
        ]
        if walk_forward_rows:
            st.markdown("**Expanding-window walk-forward test periods** (strategy parameters remain fixed)")
            st.dataframe(pd.DataFrame(walk_forward_rows), use_container_width=True, hide_index=True)

    with st.expander("Pivot sensitivity (descriptive; not an optimizer)"):
        st.caption("Compares the unchanged strategy across pivot widths. Do not select a setting using the final evaluation period.")
        if st.button("Calculate pivot-width sensitivity"):
            sensitivity = sensitivity_analysis(bars, config)
            st.dataframe(sensitivity, use_container_width=True, hide_index=True)

    st.subheader("Setup diagnostics")
    st.dataframe(diagnostics, use_container_width=True, hide_index=True)
    st.download_button(
        "Download trade history CSV",
        data=trades.to_csv(index=False).encode("utf-8"),
        file_name=f"{instrument.lower()}_gap_reversal_trades.csv",
        mime="text/csv",
    )
