"""Turn per-ticker snapshots into a table, summary strings, an overall bias, and screens."""
import numpy as np
import pandas as pd

from signals.indicators import RS_MA_WINDOW, RS_WINDOW, snapshot

CROSS_COLS = ("MACD_x", "SMA_x", "CCI_x", "VWAP_x", "Support_x", "Resistance_x", "EMA_x",
             "SMA150_x", "CMF_x", "HA_x")
# ATR_x is deliberately excluded: it flags volatility expanding/contracting, not a
# bullish/bearish direction, so it shouldn't move the net Bias score either way.
# RS_x / RS_MA_x (relative strength vs SPY) are left out too for now, so adding them
# didn't shift anyone's existing Bias results; they're screenable on their own.


def build_table(prices: dict[str, pd.DataFrame], lookback: int = 3,
                benchmark_close: pd.Series | None = None, trend_sma: int = 150,
                rs_window: int = RS_WINDOW, rs_ma: int = RS_MA_WINDOW) -> pd.DataFrame:
    rows = {t: snapshot(df, lookback, benchmark_close, trend_sma, rs_window, rs_ma)
            for t, df in prices.items()}
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("Ticker")


def add_sector_relative_beta(table: pd.DataFrame, sector_col: str = "GICS Sector",
                             min_peers: int = 3) -> pd.DataFrame:
    """Adds 'Sector Beta' (the sector peer group's average Beta) and 'Beta vs
    Sector' (this ticker's Beta divided by that average) - a peer-relative
    read on beta, not just a market-relative one.

    The peer average is leave-one-out: a ticker's own Beta is excluded from
    its own comparison group, so it can't dominate a small sample. It also
    only uses whichever sector peers are currently loaded in the app (not the
    full 500), and requires at least `min_peers` *other* tickers with a valid
    Beta in the same sector before showing a comparison - below that, both
    new columns are NaN rather than a noisy ratio from a near-empty group.

    If `sector_col` isn't present at all (e.g. a custom, non-sector ticker
    list has no sector info to compare against), both columns are added as
    all-NaN rather than raising.
    """
    table = table.copy()
    if sector_col not in table.columns or "Beta" not in table.columns:
        table["Sector Beta"] = np.nan
        table["Beta vs Sector"] = np.nan
        return table

    grp = table.groupby(sector_col)["Beta"]
    sector_n = grp.transform("count")     # non-NaN Betas in the sector (pandas count skips NaN)
    sector_sum = grp.transform("sum")     # sum of non-NaN Betas in the sector

    has_own = table["Beta"].notna()
    loo_sum = sector_sum - table["Beta"].fillna(0)
    loo_n = sector_n - has_own.astype(int)

    sector_avg = loo_sum / loo_n.replace(0, np.nan)
    sector_avg = sector_avg.where(loo_n >= min_peers)

    table["Sector Beta"] = sector_avg
    table["Beta vs Sector"] = table["Beta"] / sector_avg.replace(0, np.nan)
    return table


def _summarize(row, rsi_low: float, rsi_high: float, trend_sma: int = 150) -> str:
    parts = []
    for col, label in (("MACD_x", "MACD"), ("SMA_x", "SMA10/50"), ("CCI_x", "CCI"),
                      ("VWAP_x", "VWAP"), ("EMA_x", "EMA9/18"), ("SMA150_x", "SMA150"),
                      ("CMF_x", "CMF"), ("HA_x", "HA")):
        if row[col]:
            parts.append(f"{label} {'↑' if row[col] > 0 else '↓'}")
    if row["Resistance_x"] > 0:
        parts.append("resistance breakout")
    elif row["Resistance_x"] < 0:
        parts.append("back below resistance")
    if row["Support_x"] < 0:
        parts.append("support breakdown")
    elif row["Support_x"] > 0:
        parts.append("bounced off support")
    if row.get("RS_x", 0) > 0:
        parts.append("RS vs SPY breakout")
    elif row.get("RS_x", 0) < 0:
        parts.append("RS vs SPY breakdown")
    if row.get("RS_MA_x", 0):
        parts.append(f"RS {'↑' if row['RS_MA_x'] > 0 else '↓'} its MA")
    if row["ATR_x"] > 0:
        parts.append("volatility expanding")
    elif row["ATR_x"] < 0:
        parts.append("volatility contracting")
    if abs(row["Streak"]) >= 2:
        parts.append(f"{'↑' if row['Streak'] > 0 else '↓'} {abs(row['Streak'])}d streak")
    if row.get("SMA_hold_above", False):
        parts.append(f"above SMA{trend_sma} {int(row['Days_Above_SMA'])}d")
    if row.get("SMA_hold_below", False):
        parts.append(f"below SMA{trend_sma} {int(row['Days_Below_SMA'])}d")
    if row["RSI"] > rsi_high:
        parts.append("RSI high")
    elif row["RSI"] < rsi_low:
        parts.append("RSI low")
    return ", ".join(parts) or "–"


def _bias(row) -> str:
    """Net direction from crossover events plus any streak of 2+ days.
    Purely mechanical (counts signals, doesn't weight them) - a quick-glance
    label, not a recommendation."""
    score = sum(row[c] for c in CROSS_COLS)
    if abs(row["Streak"]) >= 2:
        score += 1 if row["Streak"] > 0 else -1
    if score > 0:
        return "Bullish"
    if score < 0:
        return "Bearish"
    return "Neutral"


def add_summary(table: pd.DataFrame, rsi_low: float, rsi_high: float,
                days_above: int = 20, days_below: int = 20, trend_sma: int = 150) -> pd.DataFrame:
    """days_above / days_below: closes in a row above / below the trend SMA
    (length `trend_sma`, already computed by build_table) needed to flag a ticker
    as holding there ('SMA_hold_above' / 'SMA_hold_below'). A sustained state
    rather than a fresh event, so it's highlighted and screenable but doesn't
    feed Bias."""
    table = table.copy()
    table["SMA_hold_above"] = table["Days_Above_SMA"].fillna(0) >= days_above
    table["SMA_hold_below"] = table["Days_Below_SMA"].fillna(0) >= days_below
    table["Bias"] = table.apply(_bias, axis=1)
    table["Signals"] = table.apply(_summarize, axis=1, args=(rsi_low, rsi_high, trend_sma))
    return table


# name -> function(table, rsi_low, rsi_high) -> boolean mask
PRESETS = {
    "All": lambda t, lo, hi: pd.Series(True, index=t.index),
    "Bullish (any signal)": lambda t, lo, hi: t["Bias"] == "Bullish",
    "Bearish (any signal)": lambda t, lo, hi: t["Bias"] == "Bearish",
    "Oversold (RSI low)": lambda t, lo, hi: t["RSI"] < lo,
    "Overbought (RSI high)": lambda t, lo, hi: t["RSI"] > hi,
    "Bullish crossover (MACD or SMA)": lambda t, lo, hi: (t["MACD_x"] > 0) | (t["SMA_x"] > 0),
    "Bearish crossover (MACD or SMA)": lambda t, lo, hi: (t["MACD_x"] < 0) | (t["SMA_x"] < 0),
    "Resistance breakout": lambda t, lo, hi: t["Resistance_x"] > 0,
    "Support breakdown": lambda t, lo, hi: t["Support_x"] < 0,
    "EMA 9/18 bullish cross": lambda t, lo, hi: t["EMA_x"] > 0,
    "EMA 9/18 bearish cross": lambda t, lo, hi: t["EMA_x"] < 0,
    "Crossed above SMA150": lambda t, lo, hi: t["SMA150_x"] > 0,
    "Crossed below SMA150": lambda t, lo, hi: t["SMA150_x"] < 0,
    "Above trend SMA for X+ days": lambda t, lo, hi: t["SMA_hold_above"],
    "Below trend SMA for Y+ days": lambda t, lo, hi: t["SMA_hold_below"],
    "Volatility expanding (ATR)": lambda t, lo, hi: t["ATR_x"] > 0,
    "CMF bullish cross": lambda t, lo, hi: t["CMF_x"] > 0,
    "CMF bearish cross": lambda t, lo, hi: t["CMF_x"] < 0,
    "Heikin Ashi turned up": lambda t, lo, hi: t["HA_x"] > 0,
    "Heikin Ashi turned down": lambda t, lo, hi: t["HA_x"] < 0,
    "RS vs SPY breakout up": lambda t, lo, hi: t["RS_x"] > 0,
    "RS vs SPY breakdown": lambda t, lo, hi: t["RS_x"] < 0,
    "RS above its MA (outperforming SPY)": lambda t, lo, hi: t["RS_vs_MA"] > 0,
    "RS below its MA (underperforming SPY)": lambda t, lo, hi: t["RS_vs_MA"] < 0,
}

# Groups the presets for a two-level "category -> screen" dropdown in the UI,
# instead of one long flat list. Every PRESETS key must appear exactly once
# below; the assertion catches a new preset that was added without a group.
GROUPS: dict[str, list[str]] = {
    "Overall": ["All", "Bullish (any signal)", "Bearish (any signal)"],
    "RSI": ["Oversold (RSI low)", "Overbought (RSI high)"],
    "Trend crossovers": [
        "Bullish crossover (MACD or SMA)", "Bearish crossover (MACD or SMA)",
        "EMA 9/18 bullish cross", "EMA 9/18 bearish cross",
        "Crossed above SMA150", "Crossed below SMA150",
        "Above trend SMA for X+ days", "Below trend SMA for Y+ days",
        "CMF bullish cross", "CMF bearish cross",
        "Heikin Ashi turned up", "Heikin Ashi turned down",
    ],
    "Price levels": ["Resistance breakout", "Support breakdown"],
    "Volatility": ["Volatility expanding (ATR)"],
    "Relative strength": [
        "RS vs SPY breakout up", "RS vs SPY breakdown",
        "RS above its MA (outperforming SPY)", "RS below its MA (underperforming SPY)",
    ],
}

assert sorted(name for names in GROUPS.values() for name in names) == sorted(PRESETS), (
    "GROUPS must list every PRESETS key exactly once - update GROUPS alongside PRESETS."
)


# Single conditions for the build-your-own screen: the user picks any number and
# the table keeps rows matching all (or any) of them, on top of the chosen Screen.
# Same signature as PRESETS. Crossovers use the same lookback window as the table.
CONDITIONS = {
    "Bias: Bullish": lambda t, lo, hi: t["Bias"] == "Bullish",
    "Bias: Bearish": lambda t, lo, hi: t["Bias"] == "Bearish",
    "RSI oversold": lambda t, lo, hi: t["RSI"] < lo,
    "RSI overbought": lambda t, lo, hi: t["RSI"] > hi,
    "MACD crossed up": lambda t, lo, hi: t["MACD_x"] > 0,
    "MACD crossed down": lambda t, lo, hi: t["MACD_x"] < 0,
    "SMA 10/50 crossed up": lambda t, lo, hi: t["SMA_x"] > 0,
    "SMA 10/50 crossed down": lambda t, lo, hi: t["SMA_x"] < 0,
    "EMA 9/18 crossed up": lambda t, lo, hi: t["EMA_x"] > 0,
    "EMA 9/18 crossed down": lambda t, lo, hi: t["EMA_x"] < 0,
    "CCI crossed up": lambda t, lo, hi: t["CCI_x"] > 0,
    "CCI crossed down": lambda t, lo, hi: t["CCI_x"] < 0,
    "CMF crossed up": lambda t, lo, hi: t["CMF_x"] > 0,
    "CMF crossed down": lambda t, lo, hi: t["CMF_x"] < 0,
    "Heikin Ashi turned up": lambda t, lo, hi: t["HA_x"] > 0,
    "Heikin Ashi turned down": lambda t, lo, hi: t["HA_x"] < 0,
    "Crossed above VWAP": lambda t, lo, hi: t["VWAP_x"] > 0,
    "Crossed below VWAP": lambda t, lo, hi: t["VWAP_x"] < 0,
    "Crossed above SMA150": lambda t, lo, hi: t["SMA150_x"] > 0,
    "Crossed below SMA150": lambda t, lo, hi: t["SMA150_x"] < 0,
    "Resistance breakout": lambda t, lo, hi: t["Resistance_x"] > 0,
    "Back below resistance": lambda t, lo, hi: t["Resistance_x"] < 0,
    "Support breakdown": lambda t, lo, hi: t["Support_x"] < 0,
    "Bounced off support": lambda t, lo, hi: t["Support_x"] > 0,
    "Volatility expanding (ATR)": lambda t, lo, hi: t["ATR_x"] > 0,
    "Volatility contracting (ATR)": lambda t, lo, hi: t["ATR_x"] < 0,
    "Above SMA200": lambda t, lo, hi: t["Above_SMA200"].astype(bool),
    "Below SMA200": lambda t, lo, hi: ~t["Above_SMA200"].astype(bool),
    "Above trend SMA for X+ days": lambda t, lo, hi: t["SMA_hold_above"],
    "Below trend SMA for Y+ days": lambda t, lo, hi: t["SMA_hold_below"],
    "Up streak (2+ days)": lambda t, lo, hi: t["Streak"] >= 2,
    "Down streak (2+ days)": lambda t, lo, hi: t["Streak"] <= -2,
    "RS vs SPY breakout up": lambda t, lo, hi: t["RS_x"] > 0,
    "RS vs SPY breakdown": lambda t, lo, hi: t["RS_x"] < 0,
    "RS above its MA (outperforming SPY)": lambda t, lo, hi: t["RS_vs_MA"] > 0,
    "RS below its MA (underperforming SPY)": lambda t, lo, hi: t["RS_vs_MA"] < 0,
    "RS crossed above its MA": lambda t, lo, hi: t["RS_MA_x"] > 0,
    "RS crossed below its MA": lambda t, lo, hi: t["RS_MA_x"] < 0,
}


# One-line, plain-language meaning of each CONDITIONS entry, shown under the
# build-your-own multi-select for every condition the user picks.
CONDITION_ABOUT: dict[str, str] = {
    "Bias: Bullish": "More of its recent signals point up than down.",
    "Bias: Bearish": "More of its recent signals point down than up.",
    "RSI oversold": "RSI is below the oversold level: it has fallen hard and fast lately.",
    "RSI overbought": "RSI is above the overbought level: it has risen hard and fast lately.",
    "MACD crossed up": "Momentum just turned up (MACD crossed above its signal line).",
    "MACD crossed down": "Momentum just turned down (MACD crossed below its signal line).",
    "SMA 10/50 crossed up": "The 10-day average crossed above the 50-day: short-term trend turned up.",
    "SMA 10/50 crossed down": "The 10-day average crossed below the 50-day: short-term trend turned down.",
    "EMA 9/18 crossed up": "A faster version of the average cross just turned up.",
    "EMA 9/18 crossed down": "A faster version of the average cross just turned down.",
    "CCI crossed up": "Price moved back above its recent typical level (CCI crossed above 0).",
    "CCI crossed down": "Price slipped below its recent typical level (CCI crossed below 0).",
    "CMF crossed up": "Money flow turned positive: buying volume now outweighs selling.",
    "CMF crossed down": "Money flow turned negative: selling volume now outweighs buying.",
    "Heikin Ashi turned up": "The smoothed (Heikin Ashi) candles just flipped from red to green.",
    "Heikin Ashi turned down": "The smoothed (Heikin Ashi) candles just flipped from green to red.",
    "Crossed above VWAP": "Closed above its 20-day volume-weighted average price.",
    "Crossed below VWAP": "Closed below its 20-day volume-weighted average price.",
    "Crossed above SMA150": "Closed back above its 150-day average, the intermediate trend line.",
    "Crossed below SMA150": "Closed below its 150-day average, the intermediate trend line.",
    "Resistance breakout": "Closed above its prior 20-day high (resistance).",
    "Back below resistance": "Fell back under a resistance level it had broken above.",
    "Support breakdown": "Closed below its prior 20-day low (support).",
    "Bounced off support": "Climbed back above a support level it had dipped under.",
    "Volatility expanding (ATR)": "Daily price swings are getting bigger than usual.",
    "Volatility contracting (ATR)": "Daily price swings are getting smaller than usual.",
    "Above SMA200": "Price is above its 200-day average: the long-term trend is up.",
    "Below SMA200": "Price is below its 200-day average: the long-term trend is down.",
    "Above trend SMA for X+ days": "Has closed above the trend SMA for at least X days in a row.",
    "Below trend SMA for Y+ days": "Has closed below the trend SMA for at least Y days in a row.",
    "Up streak (2+ days)": "Has closed higher 2 or more days in a row.",
    "Down streak (2+ days)": "Has closed lower 2 or more days in a row.",
    "RS vs SPY breakout up": "Its performance vs SPY just hit a new high for the breakout window.",
    "RS vs SPY breakdown": "Its performance vs SPY just hit a new low for the breakout window.",
    "RS above its MA (outperforming SPY)": "It is currently in a phase of beating SPY.",
    "RS below its MA (underperforming SPY)": "It is currently in a phase of lagging SPY.",
    "RS crossed above its MA": "It just started beating SPY after a stretch of lagging.",
    "RS crossed below its MA": "It just started lagging SPY after a stretch of beating it.",
}

assert sorted(CONDITION_ABOUT) == sorted(CONDITIONS), (
    "CONDITION_ABOUT must describe every CONDITIONS entry - update it alongside CONDITIONS."
)


# Ready-made combinations of CONDITIONS for the "Start from a combo" dropdown.
# Picking one fills the build-your-own multi-select (and the All/Any toggle),
# which the user can then edit. name -> {"side", "conditions", "match", "about"}.
# "about" is a one-line, plain-language meaning shown under the dropdown.
# Mechanical filters, not recommendations.
COMBOS: dict[str, dict] = {
    "Leader breaking out": {
        "side": "Bullish", "match": "all",
        "conditions": ["Resistance breakout", "RS above its MA (outperforming SPY)", "Above SMA200"],
        "about": "Breaking out to a new high while beating SPY, inside a long-term uptrend.",
    },
    "Breakout with buyers behind it": {
        "side": "Bullish", "match": "all",
        "conditions": ["Resistance breakout", "CMF crossed up"],
        "about": "Money is flowing in as it breaks out, so the move is less likely to be a fakeout.",
    },
    "Momentum turning up in an uptrend": {
        "side": "Bullish", "match": "all",
        "conditions": ["MACD crossed up", "Heikin Ashi turned up", "Above SMA200"],
        "about": "Short-term momentum just flipped up, and the long-term trend agrees.",
    },
    "Emerging leader": {
        "side": "Bullish", "match": "all",
        "conditions": ["RS crossed above its MA", "Crossed above SMA150"],
        "about": "Just started outperforming SPY and got back above its intermediate trend line.",
    },
    "Steady leader": {
        "side": "Bullish", "match": "all",
        "conditions": ["Above trend SMA for X+ days", "RS above its MA (outperforming SPY)"],
        "about": "Has held above its trend line for X+ days and is still beating SPY.",
    },
    "Bounce off support": {
        "side": "Bullish", "match": "all",
        "conditions": ["Bounced off support", "RSI oversold"],
        "about": "A beaten-down (oversold) stock that just held a support level.",
    },
    "Any fresh bullish turn": {
        "side": "Bullish", "match": "any",
        "conditions": ["MACD crossed up", "SMA 10/50 crossed up", "EMA 9/18 crossed up",
                       "Heikin Ashi turned up"],
        "about": "Wide net: any of the short-term trend signals just turned up.",
    },
    "Outperformance breakout": {
        "side": "Bullish", "match": "all",
        "conditions": ["RS vs SPY breakout up", "Above SMA200"],
        "about": "Its performance vs SPY just hit a new high, in an uptrend. Often comes before "
                 "the price breaks out.",
    },
    "Stretched, may need a rest": {
        "side": "Caution", "match": "all",
        "conditions": ["RSI overbought", "Volatility expanding (ATR)"],
        "about": "Has run hot and its swings are getting bigger. A watch list for taking "
                 "profits, not a sell signal.",
    },
    "Failed breakout": {
        "side": "Caution", "match": "all",
        "conditions": ["Back below resistance", "MACD crossed down"],
        "about": "Poked above resistance, fell back, and momentum rolled over.",
    },
    "Breaking down": {
        "side": "Caution", "match": "all",
        "conditions": ["Support breakdown", "Below SMA200", "RS below its MA (underperforming SPY)"],
        "about": "Losing support, in a long-term downtrend, and lagging SPY.",
    },
    "Chronic laggard": {
        "side": "Caution", "match": "all",
        "conditions": ["Below trend SMA for Y+ days", "RS below its MA (underperforming SPY)"],
        "about": "Has stayed under its trend line for Y+ days and keeps underperforming SPY.",
    },
    "Losing the trend": {
        "side": "Caution", "match": "all",
        "conditions": ["Crossed below SMA150", "RS crossed below its MA"],
        "about": "Just broke its intermediate trend line and started lagging SPY. Worth a "
                 "look if you own it.",
    },
    "Selling pressure building": {
        "side": "Caution", "match": "all",
        "conditions": ["Crossed below VWAP", "CMF crossed down", "Down streak (2+ days)"],
        "about": "Fell under VWAP, money is flowing out, and it has closed down 2+ days in a row.",
    },
}

assert all(c in CONDITIONS for combo in COMBOS.values() for c in combo["conditions"]), (
    "COMBOS may only use CONDITIONS names."
)


def condition_mask(table: pd.DataFrame, names: list[str], rsi_low: float, rsi_high: float,
                   match: str = "all") -> pd.Series:
    """Rows matching all (match='all') or any (match='any') of the named CONDITIONS.
    No conditions picked -> every row passes."""
    if not names:
        return pd.Series(True, index=table.index)
    masks = pd.concat([CONDITIONS[n](table, rsi_low, rsi_high).fillna(False).astype(bool)
                       for n in names], axis=1)
    return masks.all(axis=1) if match == "all" else masks.any(axis=1)
