import numpy as np
import pandas as pd
import pytest

from signals.indicators import (beta, compute_indicators, cross_events, current_streak, days_above,
                                days_below, heikin_ashi, relative_strength, rsi, snapshot)
from signals.summary import (COMBOS, CONDITION_ABOUT, CONDITIONS, CROSS_COLS, GROUPS, PRESETS, add_sector_relative_beta, add_summary,
                             build_table, condition_mask)


def _ohlcv(close):
    close = pd.Series(close, index=pd.bdate_range("2025-01-01", periods=len(close)), dtype=float)
    return pd.DataFrame({"Open": close, "High": close + 1, "Low": close - 1,
                         "Close": close, "Volume": 1000.0})


def test_rsi_monotonic_up_is_100():
    assert rsi(pd.Series(np.arange(1.0, 60.0))).iloc[-1] == 100


def test_rsi_bounds():
    r = rsi(pd.Series(np.random.default_rng(0).normal(100, 2, 300).cumsum())).dropna()
    assert ((r >= 0) & (r <= 100)).all()


def test_cross_events_detects_and_ignores_warmup():
    a = pd.Series([np.nan, 1, 1, 3, 3, 0])
    b = pd.Series([np.nan, 2, 2, 2, 2, 2])
    assert cross_events(a, b).tolist() == [0, 0, 0, 1, 0, -1]


def test_streak():
    assert current_streak(pd.Series([5, 4, 3, 4, 5, 6])) == 3
    assert current_streak(pd.Series([1, 2, 3, 2, 1])) == -2
    assert current_streak(pd.Series([1, 1])) == 0


def test_sma_matches_manual():
    df = compute_indicators(_ohlcv(range(1, 101)))
    assert df["SMA_10"].iloc[-1] == np.mean(range(91, 101))


def test_flat_prices_give_zero_macd():
    df = compute_indicators(_ohlcv([50] * 120))
    assert df["MACD"].abs().max() < 1e-9


def test_snapshot_keys_and_streak():
    s = snapshot(_ohlcv(range(1, 260)), lookback=3)
    assert s["Streak"] == 258 and s["Above_SMA200"] is True
    assert s["From_52w_High"] < 0.01 and s["RSI"] == 100


def test_resistance_breakout_on_new_high():
    # Flat at 100 for 40 days, then a sharp jump: today's close should be
    # flagged as a resistance breakout (using the *prior* 20-day high, not today's).
    closes = [100.0] * 40 + [110.0]
    df = compute_indicators(_ohlcv(closes))
    assert df["Resistance"].iloc[-1] == 101.0  # prior day's high (100 + 1), shifted
    assert df["Resistance_x"].iloc[-1] == 1


def test_support_breakdown_on_sharp_drop():
    closes = [100.0] * 40 + [90.0]
    df = compute_indicators(_ohlcv(closes))
    assert df["Support"].iloc[-1] == 99.0  # prior day's low (100 - 1), shifted
    assert df["Support_x"].iloc[-1] == -1


def test_vwap_close_to_price_when_flat():
    df = compute_indicators(_ohlcv([50.0] * 60))
    assert abs(df["VWAP"].iloc[-1] - 50.0) < 1e-9


def test_vwap_between_recent_high_and_low_on_trend():
    df = compute_indicators(_ohlcv(range(1, 101)))
    last = df.iloc[-1]
    assert df["Low"].iloc[-20:].min() <= last["VWAP"] <= df["High"].iloc[-20:].max()


def test_snapshot_includes_new_fields():
    s = snapshot(_ohlcv(list(range(1, 41)) + [55]), lookback=3)
    for key in ("Support", "Resistance", "VWAP", "Support_x", "Resistance_x", "VWAP_x"):
        assert key in s
    assert s["Resistance_x"] == 1  # the jump to 55 breaks above the prior range


def test_sma_150_needs_enough_bars():
    df = compute_indicators(_ohlcv(range(1, 201)))
    assert df["SMA_150"].iloc[-1] == np.mean(range(51, 201))
    assert pd.isna(df["SMA_150"].iloc[100])  # fewer than 150 bars so far


def test_ema_flat_equals_price():
    df = compute_indicators(_ohlcv([50.0] * 60))
    assert df["EMA_9"].iloc[-1] == 50.0
    assert df["EMA_18"].iloc[-1] == 50.0


def test_atr_converges_to_constant_true_range():
    # For this fixture (High=Close+1, Low=Close-1, Close rising by 1/day),
    # every day's true range works out to exactly 2, so ATR should converge to 2.
    df = compute_indicators(_ohlcv(range(1, 101)))
    assert abs(df["ATR"].iloc[-1] - 2.0) < 1e-9


def test_ema_crossover_detects_fast_over_slow():
    # A sharp jump should pull the fast EMA9 above the slower EMA18.
    closes = [50.0] * 60 + [70.0] * 5
    df = compute_indicators(_ohlcv(closes))
    assert (df["EMA_x"].iloc[-5:] == 1).any()


def test_price_crosses_above_sma150():
    closes = [50.0] * 160 + [80.0]
    df = compute_indicators(_ohlcv(closes))
    assert df["SMA150_x"].iloc[-1] == 1


def test_atr_expansion_flagged_after_volatility_jump():
    # Long calm stretch (small constant range) then a sudden much wider range:
    # ATR should cross above its own 20-day average.
    calm = [100.0 + 0.01 * i for i in range(60)]
    df = compute_indicators(_ohlcv(calm))
    df.loc[df.index[-1], ["High", "Low"]] = [130.0, 70.0]  # manual volatility spike
    # recompute ATR/ATR_SMA/ATR_x on the modified frame
    from signals.indicators import cross_events
    prev_close = df["Close"].shift(1)
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - prev_close).abs(),
                   (df["Low"] - prev_close).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    atr_sma = atr.rolling(20).mean()
    x = cross_events(atr, atr_sma)
    assert x.iloc[-1] == 1


def test_snapshot_includes_all_new_cross_fields():
    s = snapshot(_ohlcv([50.0] * 60 + [70.0] * 5), lookback=3)
    for key in ("EMA_x", "SMA150_x", "ATR_x", "SMA_150", "ATR"):
        assert key in s


def test_beta_recovers_known_value():
    idx = pd.bdate_range("2024-01-01", periods=300)
    rng = np.random.default_rng(3)
    bench_ret = rng.normal(0, 0.01, 300)
    true_beta = 1.5
    stock_ret = true_beta * bench_ret + rng.normal(0, 0.005, 300)
    bench_close = pd.Series(100 * np.cumprod(1 + bench_ret), index=idx)
    stock_close = pd.Series(100 * np.cumprod(1 + stock_ret), index=idx)
    b = beta(stock_close, bench_close, window=252)
    assert abs(b - true_beta) < 0.15


def test_self_beta_is_one():
    idx = pd.bdate_range("2024-01-01", periods=300)
    close = pd.Series(100 + np.random.default_rng(1).normal(0, 1, 300).cumsum(), index=idx)
    assert abs(beta(close, close) - 1.0) < 1e-9


def test_beta_nan_on_insufficient_overlap():
    idx = pd.bdate_range("2024-01-01", periods=10)
    close = pd.Series(np.arange(100, 110), index=idx, dtype=float)
    assert np.isnan(beta(close, close, window=252, min_periods=40))


def test_snapshot_beta_key_present_and_nan_without_benchmark():
    s = snapshot(_ohlcv(range(1, 60)), lookback=3)
    assert "Beta" in s and np.isnan(s["Beta"])


def test_snapshot_beta_populated_with_benchmark():
    idx = pd.bdate_range("2024-01-01", periods=300)
    rng = np.random.default_rng(5)
    bench_ret = rng.normal(0, 0.01, 300)
    bench_close = pd.Series(100 * np.cumprod(1 + bench_ret), index=idx)
    stock_close = pd.Series(100 * np.cumprod(1 + 1.2 * bench_ret + rng.normal(0, 0.003, 300)), index=idx)
    df = pd.DataFrame({"Open": stock_close, "High": stock_close + 1, "Low": stock_close - 1,
                       "Close": stock_close, "Volume": 1000.0}, index=idx)
    s = snapshot(df, lookback=3, benchmark_close=bench_close)
    assert not np.isnan(s["Beta"])
    assert 0.9 < s["Beta"] < 1.5


def test_sector_relative_beta_leave_one_out():
    table = pd.DataFrame({
        "Beta": [1.0, 1.5, 2.0, 1.2, 0.5, 0.6],
        "GICS Sector": ["Tech", "Tech", "Tech", "Tech", "Utilities", "Utilities"],
    }, index=["A", "B", "C", "D", "E", "F"])
    out = add_sector_relative_beta(table, min_peers=3)

    expected_a_avg = (1.5 + 2.0 + 1.2) / 3  # A's own beta excluded
    assert abs(out.loc["A", "Sector Beta"] - expected_a_avg) < 1e-9
    assert abs(out.loc["A", "Beta vs Sector"] - (1.0 / expected_a_avg)) < 1e-9

    # Utilities only has 2 tickers -> 1 peer left after excluding self -> below min_peers
    assert np.isnan(out.loc["E", "Sector Beta"])
    assert np.isnan(out.loc["F", "Beta vs Sector"])


def test_sector_relative_beta_handles_missing_own_beta():
    table = pd.DataFrame({
        "Beta": [1.0, 1.5, 2.0, 1.2, np.nan],
        "GICS Sector": ["Tech"] * 5,
    }, index=["A", "B", "C", "D", "E"])
    out = add_sector_relative_beta(table, min_peers=3)
    expected_e_avg = (1.0 + 1.5 + 2.0 + 1.2) / 4  # nothing of E's own to exclude
    assert abs(out.loc["E", "Sector Beta"] - expected_e_avg) < 1e-9
    assert np.isnan(out.loc["E", "Beta vs Sector"])  # no own beta to form a ratio with


def test_sector_relative_beta_without_sector_column_is_safe():
    table = pd.DataFrame({"Beta": [1.0, 1.2]}, index=["X", "Y"])
    out = add_sector_relative_beta(table)
    assert out["Sector Beta"].isna().all()
    assert out["Beta vs Sector"].isna().all()


def test_cmf_crosses_zero_from_buying_to_selling_pressure():
    # Up-leg: close sits near the top of each day's range (buying pressure ->
    # positive CMF). Down-leg: close sits near the bottom (selling pressure ->
    # negative CMF). Symmetric High/Low around Close would make the money-flow
    # multiplier exactly zero regardless of trend, so the range has to be skewed.
    n_up, n_down = 40, 20
    closes = list(range(100, 100 + n_up)) + list(range(100 + n_up, 100 + n_up - n_down, -1))
    idx = pd.bdate_range("2025-01-01", periods=len(closes))
    close = pd.Series(closes, index=idx, dtype=float)
    high = close.copy()
    low = close.copy()
    high.iloc[:n_up] = close.iloc[:n_up] + 0.2   # up-leg: close near the high
    low.iloc[:n_up] = close.iloc[:n_up] - 2.0
    high.iloc[n_up:] = close.iloc[n_up:] + 2.0    # down-leg: close near the low
    low.iloc[n_up:] = close.iloc[n_up:] - 0.2
    df = pd.DataFrame({
        "Open": close, "High": high, "Low": low, "Close": close, "Volume": 1_000_000.0,
    }, index=idx)
    out = compute_indicators(df)
    assert out["CMF"].iloc[n_up - 5] > 0           # well into the up-leg: positive
    assert out["CMF"].iloc[-5] < 0                 # well into the down-leg: negative
    assert (out["CMF_x"] == -1).any()              # a bearish zero-cross happened somewhere


def test_cmf_in_cross_cols_and_bias():
    assert "CMF_x" in CROSS_COLS


def test_days_above_counts_run_ending_today():
    close = pd.Series([5.0, 12, 13, 9, 11, 12, 14])
    level = pd.Series([10.0] * 7)
    assert days_above(close, level) == 3  # 11, 12, 14 after the dip to 9


def test_days_above_zero_when_below_and_nan_in_warmup():
    level = pd.Series([10.0] * 4)
    assert days_above(pd.Series([12.0, 12, 12, 8]), level) == 0
    assert days_above(pd.Series([12.0, 12, 12, 12]), level) == 4
    assert np.isnan(days_above(pd.Series([12.0, 12]), pd.Series([np.nan, np.nan])))


def test_days_above_stops_at_warmup_boundary():
    # Level only exists for the last 3 bars: the run can't count bars before that.
    close = pd.Series([20.0] * 6)
    level = pd.Series([np.nan, np.nan, np.nan, 10, 10, 10])
    assert days_above(close, level) == 3


def test_days_below_mirrors_days_above():
    level = pd.Series([10.0] * 6)
    assert days_below(pd.Series([12.0, 8, 9, 7, 11, 9]), level) == 1
    assert days_below(pd.Series([12.0, 8, 9, 7, 6, 9]), level) == 5
    assert days_below(pd.Series([8.0, 8, 12]), pd.Series([10.0] * 3)) == 0
    assert np.isnan(days_below(pd.Series([8.0]), pd.Series([np.nan])))


def test_snapshot_days_above_and_below_trend_sma():
    # 160 flat bars then 30 rising bars: SMA150 exists from bar 150 on; the close
    # sits on it (not above) while flat, then is above for each of the 30 rising bars.
    up = _ohlcv([50.0] * 160 + [50.0 + i for i in range(1, 31)])
    s = snapshot(up, lookback=3)
    assert s["Days_Above_SMA"] == 30 and s["Days_Below_SMA"] == 0
    assert s["Trend_SMA"] == pytest.approx(up["Close"].iloc[-150:].mean())
    down = _ohlcv([50.0] * 160 + [50.0 - i for i in range(1, 31)])
    s = snapshot(down, lookback=3)
    assert s["Days_Below_SMA"] == 30 and s["Days_Above_SMA"] == 0
    # A shorter trend SMA has a value where SMA150 is still warming up.
    short = _ohlcv([50.0] * 40 + [50.0 + i for i in range(1, 11)])
    assert np.isnan(snapshot(short, lookback=3)["Days_Above_SMA"])
    s20 = snapshot(short, lookback=3, trend_sma=20)
    assert s20["Days_Above_SMA"] == 10
    assert s20["Trend_SMA"] == pytest.approx(short["Close"].iloc[-20:].mean())


def test_sma_hold_flags_and_presets_respect_thresholds():
    t = pd.DataFrame({"Days_Above_SMA": [5.0, 20.0, 45.0, np.nan, 0.0],
                      "Days_Below_SMA": [0.0, 0.0, 0.0, np.nan, 12.0],
                      "Streak": 0, "RSI": 50.0, **{c: 0 for c in CROSS_COLS}, "ATR_x": 0},
                     index=["A", "B", "C", "D", "E"])
    out = add_summary(t, 30, 70, days_above=20, days_below=10, trend_sma=100)
    assert out["SMA_hold_above"].tolist() == [False, True, True, False, False]
    assert out["SMA_hold_below"].tolist() == [False, False, False, False, True]
    assert PRESETS["Above trend SMA for X+ days"](out, 30, 70).tolist() == [False, True, True, False, False]
    assert PRESETS["Below trend SMA for Y+ days"](out, 30, 70).tolist() == [False, False, False, False, True]
    assert "above SMA100 45d" in out.loc["C", "Signals"]
    assert "below SMA100 12d" in out.loc["E", "Signals"]
    assert (out["Bias"] == "Neutral").all()  # a held state doesn't move Bias
    out2 = add_summary(t, 30, 70, days_above=40, days_below=15)
    assert out2["SMA_hold_above"].tolist() == [False, False, True, False, False]
    assert not out2["SMA_hold_below"].any()


def test_every_condition_runs_on_a_real_table():
    prices = {"UP": _ohlcv([50.0 + 0.3 * i for i in range(260)]),
              "DOWN": _ohlcv([150.0 - 0.3 * i for i in range(260)])}
    t = add_summary(build_table(prices, lookback=3), 30, 70)
    for name, fn in CONDITIONS.items():
        mask = fn(t, 30, 70)
        assert mask.dtype == bool and mask.index.equals(t.index), name
    assert condition_mask(t, ["Above SMA200", "Up streak (2+ days)"], 30, 70).tolist() == [True, False]
    assert condition_mask(t, ["Below SMA200", "Above trend SMA for X+ days"], 30, 70,
                          match="any").tolist() == [True, True]


def test_condition_mask_all_vs_any_and_empty():
    t = pd.DataFrame({"RSI": [20.0, 20.0, 80.0, np.nan], "MACD_x": [1, 0, 1, 1]},
                     index=["A", "B", "C", "D"])
    names = ["RSI oversold", "MACD crossed up"]
    assert condition_mask(t, names, 30, 70).tolist() == [True, False, False, False]
    assert condition_mask(t, names, 30, 70, match="any").tolist() == [True, True, True, True]
    assert condition_mask(t, [], 30, 70).all()


def test_heikin_ashi_matches_hand_computed_bars():
    df = pd.DataFrame({"Open": [10.0, 11.0, 12.0], "High": [12.0, 13.0, 14.0],
                       "Low": [9.0, 10.0, 11.0], "Close": [11.0, 12.0, 13.0]})
    ha = heikin_ashi(df)
    assert ha["HA_Close"].tolist() == [10.5, 11.5, 12.5]
    assert ha["HA_Open"].tolist() == [10.5, 10.5, 11.0]   # seed (10+11)/2, then prior body midpoints
    assert ha["HA_High"].tolist() == [12.0, 13.0, 14.0]
    assert ha["HA_Low"].tolist() == [9.0, 10.0, 11.0]


def test_heikin_ashi_high_low_bound_the_body():
    rng = np.random.default_rng(1)
    close = 100 + rng.normal(0, 2, 200).cumsum()
    df = pd.DataFrame({"Open": close + rng.normal(0, 1, 200), "Close": close})
    df["High"] = df[["Open", "Close"]].max(axis=1) + rng.uniform(0, 1, 200)
    df["Low"] = df[["Open", "Close"]].min(axis=1) - rng.uniform(0, 1, 200)
    ha = heikin_ashi(df)
    assert (ha["HA_High"] >= ha[["HA_Open", "HA_Close"]].max(axis=1)).all()
    assert (ha["HA_Low"] <= ha[["HA_Open", "HA_Close"]].min(axis=1)).all()
    assert (ha["HA_High"] >= df["High"]).all() and (ha["HA_Low"] <= df["Low"]).all()


def test_heikin_ashi_direction_change_signal():
    # _ohlcv bars have Open == Close, so the seed HA candle is a doji; skip it so the
    # check is about the trend turn, not the first bar.
    x = compute_indicators(_ohlcv(list(np.linspace(120, 100, 30)) + list(np.linspace(101, 130, 30))))
    x = x.iloc[2:]
    ups, downs = x.index[x["HA_x"] == 1], x.index[x["HA_x"] == -1]
    assert len(ups) == 1 and len(downs) == 0
    assert ups[0] >= x.index[28]   # turns green only once the rally starts (bar 30 before the slice)
    assert (x["HA_Close"] > x["HA_Open"]).iloc[-1]
    x = compute_indicators(_ohlcv(list(np.linspace(100, 130, 30)) + list(np.linspace(129, 100, 30)))).iloc[2:]
    assert (x["HA_x"] == -1).sum() == 1 and (x["HA_x"] == 1).sum() == 0


def test_heikin_ashi_in_snapshot_bias_screens_and_backtest():
    from signals.backtest import SIGNAL_COLUMNS
    snap = snapshot(_ohlcv(list(np.linspace(120, 100, 30)) + list(np.linspace(101, 103, 3))))
    assert snap["HA_x"] == 1
    assert "HA_x" in CROSS_COLS and SIGNAL_COLUMNS["Heikin Ashi"] == "HA_x"
    table = add_summary(build_table({"UP": _ohlcv(list(np.linspace(120, 100, 30)) + [101.0, 102.0, 103.0])}),
                        30, 70)
    assert "HA ↑" in table.loc["UP", "Signals"]
    assert PRESETS["Heikin Ashi turned up"](table, 30, 70).all()
    assert condition_mask(table, ["Heikin Ashi turned down"], 30, 70).sum() == 0


# ---------------- Relative strength vs SPY ----------------

def _series(values, start="2025-01-01"):
    return pd.Series(values, index=pd.bdate_range(start, periods=len(values)), dtype=float)


def test_rs_is_ratio_rescaled_to_100():
    stock = _series([10.0, 11.0, 12.0, 12.0])
    bench = _series([100.0, 100.0, 120.0, 96.0])
    rs = relative_strength(stock, bench, window=2, ma=2)
    assert rs["RS"].tolist() == pytest.approx([100.0, 110.0, 100.0, 125.0])
    assert rs["RS_MA"].iloc[-1] == pytest.approx(112.5)


def test_rs_flat_when_stock_tracks_benchmark():
    bench = _series(np.linspace(100, 130, 120))
    rs = relative_strength(bench * 3, bench)
    assert rs["RS"].tolist() == pytest.approx([100.0] * 120)
    assert (rs["RS_x"] == 0).all() and (rs["RS_MA_x"] == 0).all()


def test_rs_breakout_up_and_down_fire_on_each_new_high_or_low():
    bench = _series([100.0] * 80)
    # RS drifts flat-ish, then makes new highs for three days, holds (no new high),
    # then makes new lows for two days and holds.
    stock = _series([50.0 + (i % 2) * 0.1 for i in range(60)] + [55.0, 56.0, 57.0]
                    + [57.0] * 7 + [45.0, 44.0] + [44.0] * 8)
    rs = relative_strength(stock, bench, window=50, ma=20)
    ups, downs = rs.index[rs["RS_x"] == 1], rs.index[rs["RS_x"] == -1]
    assert list(ups) == list(stock.index[60:63])
    assert list(downs) == list(stock.index[70:72])
    # breakout is measured against the prior days only, not today's own value
    assert rs["RS_High"].iloc[60] == pytest.approx(rs["RS"].iloc[10:60].max())


def test_rs_breakout_needs_full_window():
    bench = _series([100.0] * 30)
    stock = _series(np.linspace(50, 80, 30))  # steady new highs, but < window bars
    rs = relative_strength(stock, bench, window=50, ma=50)
    assert (rs["RS_x"] == 0).all() and rs["RS_High"].isna().all() and rs["RS_MA"].isna().all()


def test_rs_beats_market_even_when_both_fall():
    bench = _series(np.linspace(100, 70, 100))   # market down 30%
    stock = _series(np.linspace(100, 90, 100))   # stock down only 10%
    rs = relative_strength(stock, bench, window=20, ma=20)
    assert rs["RS"].iloc[-1] > 100 and rs["RS"].iloc[-1] > rs["RS_MA"].iloc[-1]


def test_rs_missing_benchmark_days_are_nan_not_carried_forward():
    stock = _series([10.0, 11.0, 12.0, 13.0])
    bench = _series([100.0, 100.0, 100.0, 100.0]).drop(stock.index[2])
    rs = relative_strength(stock, bench, window=2, ma=2)
    assert np.isnan(rs["RS"].iloc[2]) and rs["RS"].iloc[3] == pytest.approx(130.0)


def test_rs_columns_nan_without_benchmark():
    df = compute_indicators(_ohlcv(range(1, 80)))
    assert df["RS"].isna().all() and (df["RS_x"] == 0).all() and (df["RS_MA_x"] == 0).all()
    s = snapshot(_ohlcv(range(1, 80)))
    assert np.isnan(s["RS_3M"]) and s["RS_vs_MA"] == 0 and s["RS_x"] == 0


def test_snapshot_rs_fields_with_benchmark():
    bench = _series([100.0] * 120)
    close = [50.0] * 110 + [52.0, 54.0, 56.0, 58.0, 60.0] + [60.0] * 5  # new highs, then holds
    s = snapshot(_ohlcv(close), lookback=10, benchmark_close=bench, rs_window=50, rs_ma=50)
    assert s["RS_x"] == 1 and s["RS_vs_MA"] == 1
    assert s["RS_3M"] == pytest.approx(60.0 / 50.0 - 1)
    s_short = snapshot(_ohlcv(close), lookback=3, benchmark_close=bench, rs_window=50, rs_ma=50)
    assert s_short["RS_x"] == 0  # the last new RS high was 5 bars ago


def test_rs_screens_conditions_and_bias():
    bench = _series([100.0] * 120)
    prices = {"LEAD": _ohlcv([50.0] * 115 + [52.0, 54.0, 56.0, 58.0, 60.0]),
              "LAG": _ohlcv([50.0] * 115 + [48.0, 46.0, 44.0, 42.0, 40.0])}
    t = add_summary(build_table(prices, lookback=3, benchmark_close=bench), 30, 70)
    assert "Relative strength" in GROUPS
    assert PRESETS["RS vs SPY breakout up"](t, 30, 70).tolist() == [True, False]
    assert PRESETS["RS vs SPY breakdown"](t, 30, 70).tolist() == [False, True]
    assert PRESETS["RS above its MA (outperforming SPY)"](t, 30, 70).tolist() == [True, False]
    assert PRESETS["RS below its MA (underperforming SPY)"](t, 30, 70).tolist() == [False, True]
    assert condition_mask(t, ["RS vs SPY breakout up", "RS above its MA (outperforming SPY)"],
                          30, 70).tolist() == [True, False]
    assert "RS vs SPY breakout" in t.loc["LEAD", "Signals"]
    assert "RS vs SPY breakdown" in t.loc["LAG", "Signals"]
    assert "RS_x" not in CROSS_COLS and "RS_MA_x" not in CROSS_COLS  # Bias unchanged


def test_combos_are_well_formed():
    assert COMBOS
    for name, combo in COMBOS.items():
        assert combo["side"] in ("Bullish", "Caution"), name
        assert combo["match"] in ("all", "any"), name
        assert len(combo["conditions"]) >= 2, name
        assert len(set(combo["conditions"])) == len(combo["conditions"]), name
        assert all(c in CONDITIONS for c in combo["conditions"]), name
        assert combo["about"].strip(), name


def test_combo_conditions_filter_through_condition_mask():
    t = pd.DataFrame({"Resistance_x": [1, 1, 0], "CMF_x": [1, 0, 1]})
    combo = COMBOS["Breakout with buyers behind it"]
    assert condition_mask(t, combo["conditions"], 30, 70, combo["match"]).tolist() == [True, False, False]


def test_every_condition_has_a_one_liner():
    assert sorted(CONDITION_ABOUT) == sorted(CONDITIONS)
    assert all(text.strip() and "\n" not in text for text in CONDITION_ABOUT.values())
