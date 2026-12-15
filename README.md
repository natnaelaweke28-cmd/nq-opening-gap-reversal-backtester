# NQ/MNQ Opening Gap Reversal Backtester

An open-source Python backtester and Streamlit dashboard for the specified Nasdaq futures opening-gap reversal strategy. It uses 1-minute OHLCV bars, confirmed swing pivots, a configurable New York regular session, and no technical indicators or parameter optimization.

> **Risk notice:** This is a research and simulation tool, not investment advice. Futures are leveraged and can produce losses exceeding deposits. Backtests depend on data quality and assumptions; past simulated performance does not predict future results.

## Requirements and quick start

Python 3.10 or later is recommended.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Upload a CSV in the dashboard, select NQ or MNQ, set the session and execution costs, and run the test. The app provides performance statistics, setup diagnostics, charts, chronological evaluation, and a downloadable trade-history CSV.

Run the test suite with:

```bash
pytest
```

## CSV format

Required column names (case-insensitive): `timestamp`, `open`, `high`, `low`, `close`, `volume`. Each row is a 1-minute candle, timestamped at the **start** of its minute. Timestamps may be naive New York local time or timezone-aware; naive timestamps are interpreted as `America/New_York`. Ambiguous or nonexistent daylight-saving timestamps are rejected rather than guessed. Timestamps must be unique and aligned to whole minutes; rows may be unordered.

`sample_data.csv` is deterministic **synthetic example data**, not historical market data. It is intentionally small and is only suitable for a quick smoke test.

## Strategy implementation and assumptions

- Bars are grouped into configurable New York sessions; defaults are 18:00–17:00 the following day, with the 17:00–18:00 maintenance break excluded. The opening candle must be present. The first 60 minutes are a no-entry period, so the earliest entry is 19:00.
- A prior session is the most recent earlier date with in-session bars. The previous and current sessions must include their opening and closing minutes; the previous session must have every expected minute so its high/low, close, and final-hour structure are reliable. Its trend uses the 60 bars from 16:00 through 16:59 (for the default session). Sessions absent from the CSV are naturally skipped; holidays need no special calendar.
- Swing highs/lows are strict local extrema with configurable left/right confirmation bars. Missing minutes invalidate a pivot window. On the current day, a pivot is not available until all right-side confirmation candles have closed.
- A bullish/bearish trend requires both the last two confirmed swing highs and last two confirmed swing lows to rise/fall. Conflicting or insufficient structure is neutral and skipped.
- The opening gap compares today's 18:00 open with the prior session's 16:59 close. It must be nonzero and match the prior final-hour trend.
- A completed 1-minute close must break the latest confirmed opposing swing level after the one-hour wait. Entry is at that candle's close; the same candle is not considered for stop/target exit because entry occurs at its close.
- The stop is beyond the latest confirmed swing on the stop side, plus the configured tick buffer. The profit target is the prior session high for longs and low for shorts. Non-profitable target/stop placement is rejected.
- One trade maximum per session. A later candle touching both stop and target is resolved as a stop first. A gap through a stop fills at the worse observed open; target limit fills use the target or a better opening price and do not receive market slippage. Open trades close at the last available in-session candle close. A data gap while a position is open closes it at the next observed open, with slippage, and labels it `data_gap`; unobserved intrabar prices cannot be reconstructed from OHLCV.
- NQ and MNQ point values default to $20 and $2 respectively; both use a 0.25-point tick. Commission is per contract per side; configured slippage is applied adversely to each entry/exit fill. P&L is reported in account currency.

Continuous futures data may contain roll adjustments that distort session gaps or prior-day highs/lows. This tool does not stitch contracts, detect roll dates, or adjust prices: provide a consistent individual-contract or appropriately adjusted dataset and account for its construction.

## Reports and evaluation

The report includes trade count, win rate, gross/net results, profit factor, average win/loss, drawdown, planned average reward/risk, expectancy, streaks, long/short, weekday, month, and gap-size breakdowns. Visualizations include equity, drawdown, monthly results, win/loss distribution, and a selected trade's close/entry/exit/stop/target chart.

The 70/30 chronological split and expanding-window walk-forward periods are reporting-only: the same fixed strategy is evaluated in each period; there is no fitting or optimization. Pivot-width sensitivity is likewise descriptive, not an optimizer. For a meaningful out-of-sample study, select the final evaluation date range before inspecting results and do not choose parameters based on that period. At least 6–12 months of quality data is recommended; the application does not fabricate or download market history.
