from datetime import date, time

import pandas as pd
import pytest

from backtester import (
    BacktestConfig,
    _confirmed_pivots,
    _session_days,
    _session_minute_index,
    load_bars,
    run_backtest,
    summarize_trades,
)


def _bar(timestamp, center, spread=0.1, volume=10):
    return {
        "timestamp": timestamp,
        "open": center,
        "high": center + spread,
        "low": center - spread,
        "close": center,
        "volume": volume,
    }


def _strategy_fixture():
    rows = []
    previous_date = date(2024, 1, 2)
    today = date(2024, 1, 3)
    start = pd.Timestamp.combine(previous_date, time(9, 30)).tz_localize("America/New_York")
    for index in range(330):
        rows.append(_bar(start + pd.Timedelta(minutes=index), 100))
    start = pd.Timestamp.combine(previous_date, time(15, 0)).tz_localize("America/New_York")
    for index in range(60):
        cycle, offset = divmod(index, 6)
        center = 100 + cycle + [0, 1, 2, 1, 0, 0.5][offset]
        rows.append(_bar(start + pd.Timedelta(minutes=index), center))

    today_start = pd.Timestamp.combine(today, time(9, 30)).tz_localize("America/New_York")
    centers = [111.5] * 63
    centers[55:63] = [111, 112, 111, 109, 110, 110, 108, 108]
    for index, center in enumerate(centers):
        spread = 0.1
        if index == 62:
            spread = 9.0
        rows.append(_bar(today_start + pd.Timedelta(minutes=index), center, spread))
    for index in range(63, 390):
        rows.append(_bar(today_start + pd.Timedelta(minutes=index), 111.5))
    return pd.DataFrame(rows)


def test_default_session_is_overnight_and_groups_across_calendar_dates():
    config = BacktestConfig()
    assert config.session_open == time(18, 0)
    assert config.session_close == time(17, 0)

    timestamps = pd.DatetimeIndex(
        [
            pd.Timestamp("2024-01-02 18:00", tz="America/New_York"),
            pd.Timestamp("2024-01-03 00:00", tz="America/New_York"),
            pd.Timestamp("2024-01-03 16:59", tz="America/New_York"),
            pd.Timestamp("2024-01-03 17:00", tz="America/New_York"),
            pd.Timestamp("2024-01-03 18:00", tz="America/New_York"),
        ]
    )
    frame = pd.DataFrame([_bar(timestamp, 100) for timestamp in timestamps])
    days = _session_days(frame, config)
    assert date(2024, 1, 2) in days
    assert date(2024, 1, 3) in days
    assert len(days[date(2024, 1, 2)]) == 3
    assert len(days[date(2024, 1, 3)]) == 1

    session_minutes = _session_minute_index(date(2024, 1, 2), config)
    assert len(session_minutes) == 1380
    assert session_minutes[0].time() == time(18, 0)
    assert session_minutes[-1].time() == time(16, 59)


def test_load_bars_localizes_naive_timestamps_and_checks_ohlc():
    bars = load_bars(pd.DataFrame([_bar("2024-01-03 09:30:00", 100)]))
    assert str(bars["timestamp"].dt.tz) == "America/New_York"
    aware = load_bars(
        pd.DataFrame(
            [
                _bar("2024-01-03T09:30:00-05:00", 100),
                _bar("2024-07-03T09:30:00-04:00", 100),
            ]
        )
    )
    assert str(aware["timestamp"].dt.tz) == "America/New_York"
    mixed = pd.DataFrame([_bar("2024-01-03 09:30:00", 100), _bar("2024-01-03T09:31:00-05:00", 100)])
    with pytest.raises(ValueError, match="cannot mix"):
        load_bars(mixed)
    invalid = pd.DataFrame([dict(_bar("2024-01-03 09:30:00", 100), high=90)])
    with pytest.raises(ValueError, match="high must"):
        load_bars(invalid)


def test_pivots_are_strict_and_skip_gaps_in_the_minute_sequence():
    times = pd.date_range("2024-01-03 09:30", periods=5, freq="min", tz="America/New_York")
    frame = pd.DataFrame(
        [_bar(times[0], 1), _bar(times[1], 2), _bar(times[2], 1), _bar(times[3], 0), _bar(times[4], 1)]
    )
    highs, lows = _confirmed_pivots(frame, 1, 1)
    assert highs == [(1, 2.1)]
    assert lows == [(3, -0.1)]

    missing = frame.drop(index=2).reset_index(drop=True)
    highs, lows = _confirmed_pivots(missing, 1, 1)
    assert highs == []
    assert lows == []


def test_bullish_previous_structure_and_gap_trigger_short_bos_stop_first():
    config = BacktestConfig(
        instrument="MNQ",
        session_open=time(9, 30),
        session_close=time(16, 0),
        swing_left=1,
        swing_right=1,
        commission_per_side=0,
        slippage_ticks=0,
    )
    trades, diagnostics = run_backtest(_strategy_fixture(), config)
    assert len(trades) == 1
    trade = trades.iloc[0]
    assert trade["side"] == "short"
    assert trade["entry_time"].time() == time(10, 31)
    assert trade["exit_reason"] == "stop"
    assert trade["exit_price"] == trade["stop_price"]
    assert diagnostics.iloc[-1]["status"] == "trade taken"


def test_neutral_or_mismatched_setups_do_not_trade():
    frame = _strategy_fixture()
    # Remove the opening gap while preserving all other bars.
    frame.loc[frame["timestamp"].dt.date == date(2024, 1, 3), ["open", "close", "high", "low"]] -= 2
    config = BacktestConfig(
        session_open=time(9, 30),
        session_close=time(16, 0),
        swing_left=1,
        swing_right=1,
        slippage_ticks=0,
    )
    trades, diagnostics = run_backtest(frame, config)
    assert trades.empty
    assert diagnostics.iloc[-1]["status"] == "gap does not match trend"


def test_target_fill_is_not_worsened_by_market_slippage():
    frame = _strategy_fixture()
    timestamp = pd.Timestamp("2024-01-03 10:32", tz="America/New_York")
    row_index = frame.index[frame["timestamp"] == timestamp][0]
    frame.loc[row_index] = _bar(timestamp, 99.5)
    config = BacktestConfig(
        session_open=time(9, 30),
        session_close=time(16, 0),
        swing_left=1,
        swing_right=1,
        slippage_ticks=2,
    )
    trades, _ = run_backtest(frame, config)
    assert trades.iloc[0]["exit_reason"] == "target"
    assert trades.iloc[0]["exit_price"] == 99.5


def test_incomplete_current_session_is_skipped():
    frame = _strategy_fixture()
    frame = frame.drop(frame.index[-1])
    config = BacktestConfig(
        session_open=time(9, 30),
        session_close=time(16, 0),
        swing_left=1,
        swing_right=1,
    )
    trades, diagnostics = run_backtest(frame, config)
    assert trades.empty
    assert diagnostics.iloc[-1]["status"] == "incomplete current session"


def test_summary_includes_commission_aware_wins_losses_and_drawdown():
    trades = pd.DataFrame(
        {
            "net_pnl": [100.0, -50.0, -25.0, 75.0],
            "gross_pnl": [105.0, -45.0, -20.0, 80.0],
            "risk_reward": [2.0, 1.0, 1.5, 2.5],
            "gap_size_points": [10.0, 20.0, 30.0, 40.0],
        }
    )
    stats = summarize_trades(trades)
    assert stats["total_trades"] == 4
    assert stats["winning_trades"] == 2
    assert stats["losing_trades"] == 2
    assert stats["net_profit"] == 100
    assert stats["consecutive_losses"] == 2
    assert stats["max_drawdown"] == -75
