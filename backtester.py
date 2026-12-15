"""Backtest the NQ/MNQ previous-session trend and opening-gap reversal strategy."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import time
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd


NY = ZoneInfo("America/New_York")
REQUIRED_COLUMNS = ("timestamp", "open", "high", "low", "close", "volume")
PRICE_COLUMNS = ("open", "high", "low", "close")
POINT_VALUES = {"NQ": 20.0, "MNQ": 2.0}


@dataclass(frozen=True)
class BacktestConfig:
    instrument: str = "NQ"
    session_open: time = time(18, 0)
    session_close: time = time(17, 0)
    swing_left: int = 2
    swing_right: int = 2
    tick_size: float = 0.25
    stop_buffer_ticks: int = 0
    contracts: int = 1
    commission_per_side: float = 2.50
    slippage_ticks: int = 1

    def __post_init__(self) -> None:
        if self.instrument not in POINT_VALUES:
            raise ValueError("instrument must be NQ or MNQ")
        if self.session_open == self.session_close:
            raise ValueError("session_open and session_close must be different")
        if self.swing_left < 1 or self.swing_right < 1:
            raise ValueError("swing_left and swing_right must be at least 1")
        if self.tick_size <= 0 or self.contracts < 1:
            raise ValueError("tick_size and contracts must be positive")
        if self.stop_buffer_ticks < 0 or self.slippage_ticks < 0:
            raise ValueError("stop buffer and slippage cannot be negative")
        if self.commission_per_side < 0:
            raise ValueError("commission_per_side cannot be negative")


def load_bars(source: Any) -> pd.DataFrame:
    """Load CSV/file-like data or normalize an existing DataFrame."""
    data = pd.read_csv(source) if not isinstance(source, pd.DataFrame) else source.copy()
    data.columns = [str(column).strip().lower() for column in data.columns]
    missing = sorted(set(REQUIRED_COLUMNS) - set(data.columns))
    if missing:
        raise ValueError(f"Missing required CSV columns: {', '.join(missing)}")

    timestamp_text = data["timestamp"].astype(str).str.strip()
    has_timezone = timestamp_text.str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$", case=False, regex=True)
    if has_timezone.any() and not has_timezone.all():
        raise ValueError("timestamp values cannot mix timezone-aware and timezone-naive formats")
    parsed = pd.to_datetime(data["timestamp"], errors="coerce", utc=bool(has_timezone.all()))
    if parsed.isna().any():
        raise ValueError("timestamp contains invalid or empty values")
    if bool(has_timezone.all()):
        parsed = parsed.dt.tz_convert(NY)
    elif parsed.dt.tz is None:
        parsed = parsed.dt.tz_localize(NY, ambiguous="raise", nonexistent="raise")
    else:
        parsed = parsed.dt.tz_convert(NY)
    if ((parsed.dt.second != 0) | (parsed.dt.microsecond != 0) | (parsed.dt.nanosecond != 0)).any():
        raise ValueError("timestamps must mark the start of whole-minute candles")
    data["timestamp"] = parsed

    for column in (*PRICE_COLUMNS, "volume"):
        data[column] = pd.to_numeric(data[column], errors="coerce")
        if data[column].isna().any() or not np.isfinite(data[column]).all():
            raise ValueError(f"{column} contains invalid or non-finite values")
    if (data["volume"] < 0).any():
        raise ValueError("volume cannot be negative")
    if (data["high"] < data[["open", "close", "low"]].max(axis=1)).any():
        raise ValueError("high must be greater than or equal to open, close, and low")
    if (data["low"] > data[["open", "close", "high"]].min(axis=1)).any():
        raise ValueError("low must be less than or equal to open, close, and high")
    if data["timestamp"].duplicated().any():
        raise ValueError("timestamp values must be unique")
    return data.sort_values("timestamp").reset_index(drop=True)


def _session_days(bars: pd.DataFrame, config: BacktestConfig) -> dict[Any, pd.DataFrame]:
    local_time = bars["timestamp"].dt.time
    overnight = config.session_open > config.session_close
    if overnight:
        in_session = (local_time >= config.session_open) | (local_time < config.session_close)
    else:
        in_session = (local_time >= config.session_open) & (local_time < config.session_close)
    session_bars = bars.loc[in_session].copy()
    if overnight:
        session_bars["session_date"] = session_bars["timestamp"].apply(
            lambda timestamp: (
                timestamp.date()
                if timestamp.time() >= config.session_open
                else (timestamp - pd.Timedelta(days=1)).date()
            )
        )
    else:
        session_bars["session_date"] = session_bars["timestamp"].dt.date
    return {
        day: frame.drop(columns="session_date").reset_index(drop=True)
        for day, frame in session_bars.groupby("session_date", sort=True)
    }


def _session_minute_index(day: Any, config: BacktestConfig) -> pd.DatetimeIndex:
    start = pd.Timestamp.combine(pd.Timestamp(day), config.session_open).tz_localize(NY)
    close_day = pd.Timestamp(day)
    if config.session_open > config.session_close:
        close_day += pd.Timedelta(days=1)
    end = pd.Timestamp.combine(close_day, config.session_close).tz_localize(NY)
    return pd.date_range(start, end - pd.Timedelta(minutes=1), freq="min")


def _confirmed_pivots(
    frame: pd.DataFrame, left: int, right: int
) -> tuple[list[tuple[int, float]], list[tuple[int, float]]]:
    """Return strict local extrema; a pivot is only usable after its right bars close."""
    highs = frame["high"].to_numpy(dtype=float)
    lows = frame["low"].to_numpy(dtype=float)
    times = frame["timestamp"].reset_index(drop=True)
    pivot_highs: list[tuple[int, float]] = []
    pivot_lows: list[tuple[int, float]] = []
    for index in range(left, len(frame) - right):
        start, stop = index - left, index + right + 1
        expected = pd.date_range(times.iloc[start], times.iloc[stop - 1], freq="min")
        if len(expected) != left + right + 1 or not times.iloc[start:stop].reset_index(drop=True).equals(
            pd.Series(expected)
        ):
            continue
        surrounding_highs = np.concatenate((highs[start:index], highs[index + 1 : stop]))
        surrounding_lows = np.concatenate((lows[start:index], lows[index + 1 : stop]))
        if highs[index] > surrounding_highs.max():
            pivot_highs.append((index, highs[index]))
        if lows[index] < surrounding_lows.min():
            pivot_lows.append((index, lows[index]))
    return pivot_highs, pivot_lows


def _trend_from_final_hour(
    previous: pd.DataFrame, config: BacktestConfig
) -> str | None:
    close_time = pd.Timestamp.combine(pd.Timestamp("2000-01-01"), config.session_close)
    start_time = (close_time - pd.Timedelta(minutes=60)).time()
    times = previous["timestamp"].dt.time
    final_hour = previous.loc[(times >= start_time) & (times < config.session_close)].reset_index(drop=True)
    if len(final_hour) != 60:
        return None
    highs, lows = _confirmed_pivots(final_hour, config.swing_left, config.swing_right)
    if len(highs) < 2 or len(lows) < 2:
        return None
    last_highs = [value for _, value in highs[-2:]]
    last_lows = [value for _, value in lows[-2:]]
    higher_highs = last_highs[1] > last_highs[0]
    higher_lows = last_lows[1] > last_lows[0]
    lower_highs = last_highs[1] < last_highs[0]
    lower_lows = last_lows[1] < last_lows[0]
    if higher_highs and higher_lows:
        return "bullish"
    if lower_highs and lower_lows:
        return "bearish"
    return None


def _slipped(price: float, side: str, action: str, ticks: int, tick_size: float) -> float:
    if not ticks:
        return price
    # A buy is made worse by a higher fill; a sell by a lower fill.
    direction = 1 if action == "buy" else -1
    return price + direction * ticks * tick_size


def _make_trade(
    *,
    day: Any,
    trend: str,
    gap_size: float,
    side: str,
    entry: float,
    exit_price: float,
    exit_reason: str,
    entry_time: pd.Timestamp,
    exit_time: pd.Timestamp,
    stop: float,
    target: float,
    config: BacktestConfig,
) -> dict[str, Any]:
    direction = 1 if side == "long" else -1
    slipped_entry = _slipped(
        entry, side, "buy" if side == "long" else "sell", config.slippage_ticks, config.tick_size
    )
    exit_action = "sell" if side == "long" else "buy"
    exit_slippage = 0 if exit_reason == "target" else config.slippage_ticks
    slipped_exit = _slipped(exit_price, side, exit_action, exit_slippage, config.tick_size)
    point_value = POINT_VALUES[config.instrument]
    gross = direction * (slipped_exit - slipped_entry) * point_value * config.contracts
    commission = 2 * config.commission_per_side * config.contracts
    planned_risk = abs(slipped_entry - stop)
    planned_reward = abs(target - slipped_entry)
    return {
        "date": day,
        "weekday": pd.Timestamp(day).day_name(),
        "month": pd.Timestamp(day).strftime("%Y-%m"),
        "instrument": config.instrument,
        "trend": trend,
        "side": side,
        "entry_time": entry_time,
        "exit_time": exit_time,
        "entry_price": slipped_entry,
        "exit_price": slipped_exit,
        "stop_price": stop,
        "target_price": target,
        "exit_reason": exit_reason,
        "contracts": config.contracts,
        "gap_size_points": gap_size,
        "gross_pnl": gross,
        "commission": commission,
        "net_pnl": gross - commission,
        "risk_reward": planned_reward / planned_risk if planned_risk else np.nan,
    }


def run_backtest(
    source: Any,
    config: BacktestConfig | None = None,
    start_date: Any | None = None,
    end_date: Any | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (trades, daily setup diagnostics) for the configured RTH session."""
    config = config or BacktestConfig()
    bars = load_bars(source)
    days = _session_days(bars, config)
    dates = sorted(days)
    if start_date is not None:
        start_date = pd.Timestamp(start_date).date()
        dates = [day for day in dates if day >= start_date]
    if end_date is not None:
        end_date = pd.Timestamp(end_date).date()
        dates = [day for day in dates if day <= end_date]

    all_dates = sorted(days)
    trades: list[dict[str, Any]] = []
    diagnostics: list[dict[str, Any]] = []
    for day in dates:
        prior = [candidate for candidate in all_dates if candidate < day]
        if not prior:
            diagnostics.append({"date": day, "status": "no previous session"})
            continue
        previous_day = prior[-1]
        previous = days[previous_day]
        current = days[day]
        if current.empty or current["timestamp"].iloc[0].time() != config.session_open:
            diagnostics.append({"date": day, "status": "missing session opening candle"})
            continue
        if not current["timestamp"].iloc[-1] == _session_minute_index(day, config)[-1]:
            diagnostics.append({"date": day, "status": "incomplete current session"})
            continue
        if not previous["timestamp"].reset_index(drop=True).equals(
            pd.Series(_session_minute_index(previous_day, config))
        ):
            diagnostics.append({"date": day, "status": "incomplete previous session"})
            continue
        trend = _trend_from_final_hour(previous, config)
        if trend is None:
            diagnostics.append({"date": day, "status": "unclear or incomplete previous final-hour structure"})
            continue
        previous_close = float(previous["close"].iloc[-1])
        today_open = float(current["open"].iloc[0])
        gap = today_open - previous_close
        gap_direction = "bullish" if gap > 0 else "bearish" if gap < 0 else "none"
        previous_high = float(previous["high"].max())
        previous_low = float(previous["low"].min())
        if gap_direction != trend:
            diagnostics.append(
                {"date": day, "trend": trend, "gap_size_points": abs(gap), "status": "gap does not match trend"}
            )
            continue

        session_start = pd.Timestamp.combine(pd.Timestamp(day), config.session_open).tz_localize(NY)
        entry_start = session_start + pd.Timedelta(minutes=60)
        close_day = pd.Timestamp(day)
        if config.session_open > config.session_close:
            close_day += pd.Timedelta(days=1)
        session_end = pd.Timestamp.combine(close_day, config.session_close).tz_localize(NY)
        highs, lows = _confirmed_pivots(current, config.swing_left, config.swing_right)
        high_by_confirmation: dict[int, list[float]] = {}
        low_by_confirmation: dict[int, list[float]] = {}
        for pivot_index, price in highs:
            confirm_index = pivot_index + config.swing_right
            high_by_confirmation.setdefault(confirm_index, []).append(price)
        for pivot_index, price in lows:
            confirm_index = pivot_index + config.swing_right
            low_by_confirmation.setdefault(confirm_index, []).append(price)
        confirmed_highs: list[float] = []
        confirmed_lows: list[float] = []
        direction = "short" if trend == "bullish" else "long"
        target = previous_low if direction == "short" else previous_high
        trade: dict[str, Any] | None = None

        for index, row in current.iterrows():
            timestamp = row["timestamp"]
            if timestamp >= entry_start and timestamp + pd.Timedelta(minutes=1) < session_end:
                if direction == "short" and confirmed_lows:
                    level = confirmed_lows[-1]
                    if float(row["close"]) < level and confirmed_highs:
                        stop = confirmed_highs[-1] + config.stop_buffer_ticks * config.tick_size
                        entry = float(row["close"])
                        actual_entry = _slipped(entry, direction, "sell", config.slippage_ticks, config.tick_size)
                        if stop > actual_entry and target < actual_entry:
                            trade = {
                                "index": index,
                                "entry": entry,
                                "stop": stop,
                                "target": target,
                                "side": direction,
                                "time": timestamp,
                            }
                elif direction == "long" and confirmed_highs:
                    level = confirmed_highs[-1]
                    if float(row["close"]) > level and confirmed_lows:
                        stop = confirmed_lows[-1] - config.stop_buffer_ticks * config.tick_size
                        entry = float(row["close"])
                        actual_entry = _slipped(entry, direction, "buy", config.slippage_ticks, config.tick_size)
                        if stop < actual_entry and target > actual_entry:
                            trade = {
                                "index": index,
                                "entry": entry,
                                "stop": stop,
                                "target": target,
                                "side": direction,
                                "time": timestamp,
                            }
            if trade is not None:
                break
            for pivot in high_by_confirmation.get(index, []):
                confirmed_highs.append(pivot)
            for pivot in low_by_confirmation.get(index, []):
                confirmed_lows.append(pivot)

        if trade is None:
            diagnostics.append(
                {"date": day, "trend": trend, "gap_size_points": abs(gap), "status": "no valid BOS trade"}
            )
            continue

        exit_reason: str | None = None
        exit_price: float | None = None
        exit_time: pd.Timestamp | None = None
        previous_timestamp = current.loc[trade["index"], "timestamp"]
        for index in range(trade["index"] + 1, len(current)):
            row = current.loc[index]
            timestamp = row["timestamp"]
            if timestamp - previous_timestamp > pd.Timedelta(minutes=1):
                exit_price = float(row["open"])
                exit_reason = "data_gap"
                exit_time = timestamp
                break
            if trade["side"] == "long":
                stop_hit = float(row["low"]) <= trade["stop"]
                target_hit = float(row["high"]) >= trade["target"]
                if stop_hit:
                    exit_price = min(float(row["open"]), trade["stop"])
                    exit_reason = "stop"
                elif target_hit:
                    exit_price = max(float(row["open"]), trade["target"])
                    exit_reason = "target"
            else:
                stop_hit = float(row["high"]) >= trade["stop"]
                target_hit = float(row["low"]) <= trade["target"]
                if stop_hit:
                    exit_price = max(float(row["open"]), trade["stop"])
                    exit_reason = "stop"
                elif target_hit:
                    exit_price = min(float(row["open"]), trade["target"])
                    exit_reason = "target"
            if exit_reason:
                exit_time = timestamp
                break
            previous_timestamp = timestamp

        if exit_reason is None:
            eligible = current[current["timestamp"] < session_end]
            last = eligible.iloc[-1]
            exit_price = float(last["close"])
            exit_time = last["timestamp"] + pd.Timedelta(minutes=1)
            exit_reason = "session_end"

        trades.append(
            _make_trade(
                day=day,
                trend=trend,
                gap_size=abs(gap),
                side=trade["side"],
                entry=trade["entry"],
                exit_price=exit_price,
                exit_reason=exit_reason,
                entry_time=trade["time"],
                exit_time=exit_time,
                stop=trade["stop"],
                target=trade["target"],
                config=config,
            )
        )
        diagnostics.append(
            {"date": day, "trend": trend, "gap_size_points": abs(gap), "status": "trade taken"}
        )

    return pd.DataFrame(trades), pd.DataFrame(diagnostics)


def summarize_trades(trades: pd.DataFrame) -> dict[str, Any]:
    """Calculate headline statistics; P&L values are in account currency."""
    if trades.empty:
        return {
            "total_trades": 0,
            "winning_trades": 0,
            "losing_trades": 0,
            "win_rate": 0.0,
            "gross_profit": 0.0,
            "gross_loss": 0.0,
            "net_profit": 0.0,
            "profit_factor": np.nan,
            "average_winner": np.nan,
            "average_loser": np.nan,
            "max_drawdown": 0.0,
            "average_risk_reward": np.nan,
            "expectancy": 0.0,
            "consecutive_wins": 0,
            "consecutive_losses": 0,
            "average_gap_size_points": np.nan,
        }
    net = trades["net_pnl"].astype(float)
    wins = net[net > 0]
    losses = net[net < 0]
    equity = net.cumsum()
    drawdown = equity - equity.cummax().clip(lower=0)
    current_wins = current_losses = max_wins = max_losses = 0
    for value in net:
        if value > 0:
            current_wins += 1
            current_losses = 0
        elif value < 0:
            current_losses += 1
            current_wins = 0
        else:
            current_wins = current_losses = 0
        max_wins = max(max_wins, current_wins)
        max_losses = max(max_losses, current_losses)
    gross_profit = float(trades.loc[trades["gross_pnl"] > 0, "gross_pnl"].sum())
    gross_loss = float(-trades.loc[trades["gross_pnl"] < 0, "gross_pnl"].sum())
    return {
        "total_trades": int(len(trades)),
        "winning_trades": int(len(wins)),
        "losing_trades": int(len(losses)),
        "win_rate": float(len(wins) / len(trades)),
        "gross_profit": gross_profit,
        "gross_loss": gross_loss,
        "net_profit": float(net.sum()),
        "profit_factor": gross_profit / gross_loss if gross_loss else np.inf if gross_profit else np.nan,
        "average_winner": float(wins.mean()) if not wins.empty else np.nan,
        "average_loser": float(losses.mean()) if not losses.empty else np.nan,
        "max_drawdown": float(drawdown.min()),
        "average_risk_reward": float(trades["risk_reward"].mean()),
        "expectancy": float(net.mean()),
        "consecutive_wins": max_wins,
        "consecutive_losses": max_losses,
        "average_gap_size_points": float(trades["gap_size_points"].mean()),
    }


def performance_tables(trades: pd.DataFrame) -> dict[str, pd.DataFrame]:
    if trades.empty:
        empty = pd.DataFrame()
        return {"by_side": empty, "by_weekday": empty, "by_month": empty, "by_gap_size": empty}

    def aggregate(grouped: Any) -> pd.DataFrame:
        return grouped["net_pnl"].agg(
            trades="count",
            net_profit="sum",
            win_rate=lambda values: float((values > 0).mean()),
            expectancy="mean",
        ).reset_index()

    gap_bucket = pd.cut(
        trades["gap_size_points"],
        bins=[-np.inf, 25, 50, 100, np.inf],
        labels=["0-25", "25-50", "50-100", "100+"],
        right=False,
    )
    return {
        "by_side": aggregate(trades.groupby("side", observed=False)),
        "by_weekday": aggregate(trades.groupby("weekday", observed=False)),
        "by_month": aggregate(trades.groupby("month", observed=False)),
        "by_gap_size": aggregate(trades.assign(gap_bucket=gap_bucket).groupby("gap_bucket", observed=False)),
    }


def chronological_splits(trades: pd.DataFrame, session_dates: list[Any]) -> dict[str, Any]:
    """Report a fixed 70/30 chronological split and expanding-window OOS folds."""
    unique_dates = sorted(set(session_dates))
    if len(unique_dates) < 2:
        return {"split_date": None, "in_sample": trades.iloc[0:0], "out_of_sample": trades, "walk_forward": []}
    split_index = max(1, min(len(unique_dates) - 1, int(len(unique_dates) * 0.7)))
    split_date = unique_dates[split_index]
    in_sample = trades[trades["date"] < split_date] if not trades.empty else trades
    out_of_sample = trades[trades["date"] >= split_date] if not trades.empty else trades
    folds = []
    start = max(1, len(unique_dates) // 2)
    step = max(1, (len(unique_dates) - start) // 3)
    for fold_start in range(start, len(unique_dates), step):
        fold_end = min(len(unique_dates), fold_start + step)
        if fold_end <= fold_start:
            continue
        fold_dates = set(unique_dates[fold_start:fold_end])
        fold_trades = trades[trades["date"].isin(fold_dates)] if not trades.empty else trades
        folds.append(
            {
                "start": unique_dates[fold_start],
                "end": unique_dates[fold_end - 1],
                "trades": fold_trades,
                "statistics": summarize_trades(fold_trades),
            }
        )
    return {
        "split_date": split_date,
        "in_sample": in_sample,
        "out_of_sample": out_of_sample,
        "walk_forward": folds,
    }


def sensitivity_analysis(source: Any, config: BacktestConfig, sensitivities: range = range(1, 6)) -> pd.DataFrame:
    """Describe fixed-strategy outcomes at alternate pivot widths; does not optimize."""
    records = []
    for width in sensitivities:
        candidate = BacktestConfig(
            instrument=config.instrument,
            session_open=config.session_open,
            session_close=config.session_close,
            swing_left=width,
            swing_right=width,
            tick_size=config.tick_size,
            stop_buffer_ticks=config.stop_buffer_ticks,
            contracts=config.contracts,
            commission_per_side=config.commission_per_side,
            slippage_ticks=config.slippage_ticks,
        )
        stats = summarize_trades(run_backtest(source, candidate)[0])
        records.append({"pivot_left_right": width, **stats})
    return pd.DataFrame(records)
