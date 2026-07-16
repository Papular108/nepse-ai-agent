"""
NEPSE Technical Indicators — with Simulated Data For Learning
Generates realistic price history and computes RSI, MACD, and Moving Averages.
The same code will work on real historical data later.
"""

import numpy as np
import pandas as pd
import ta
from datetime import datetime, timedelta
from rich import print as rprint
from rich.table import Table
from rich.console import Console
from rich.panel import Panel


def generate_realistic_history(symbol="NABIL", days=180, start_price=1200):
    """
    Generates realistic-looking OHLCV data using a random walk with drift.
    This produces data that behaves like real stock prices for learning purposes.
    """
    rprint(f"[yellow]Generating {days} days of simulated history for {symbol}...[/yellow]")

    np.random.seed(42)  # so we get the same "random" data every time

    dates = pd.date_range(end=datetime.now(), periods=days, freq='B')  # business days
    prices = [start_price]

    # Random walk with slight upward drift (realistic for growing market)
    for _ in range(days - 1):
        change_pct = np.random.normal(0.002, 0.02)  # avg 0.2% daily, 2% volatility
        new_price = prices[-1] * (1 + change_pct)
        prices.append(max(new_price, 10))  # never negative

    # Build OHLC around the close prices
    df = pd.DataFrame({'Date': dates, 'Close': prices})
    df['Open'] = df['Close'].shift(1).fillna(start_price)
    df['High'] = df[['Open', 'Close']].max(axis=1) * (1 + np.random.uniform(0, 0.015, days))
    df['Low'] = df[['Open', 'Close']].min(axis=1) * (1 - np.random.uniform(0, 0.015, days))
    df['Volume'] = np.random.randint(10000, 200000, days)

    df = df[['Date', 'Open', 'High', 'Low', 'Close', 'Volume']]
    rprint(f"[green]Generated {len(df)} days of data[/green]\n")
    return df


def add_indicators(df):
    """Add technical indicators using the 'ta' library."""
    rprint("[yellow]Computing technical indicators...[/yellow]")

    # RSI (Relative Strength Index) - momentum
    df['RSI'] = ta.momentum.RSIIndicator(close=df['Close'], window=14).rsi()

    # MACD (Moving Average Convergence Divergence) - trend
    macd = ta.trend.MACD(close=df['Close'], window_slow=26, window_fast=12, window_sign=9)
    df['MACD'] = macd.macd()
    df['MACD_Signal'] = macd.macd_signal()
    df['MACD_Diff'] = macd.macd_diff()

    # Moving Averages - trend direction
    df['SMA_20'] = ta.trend.SMAIndicator(close=df['Close'], window=20).sma_indicator()
    df['SMA_50'] = ta.trend.SMAIndicator(close=df['Close'], window=50).sma_indicator()
    df['EMA_20'] = ta.trend.EMAIndicator(close=df['Close'], window=20).ema_indicator()

    # Bollinger Bands - volatility
    bb = ta.volatility.BollingerBands(close=df['Close'], window=20, window_dev=2)
    df['BB_High'] = bb.bollinger_hband()
    df['BB_Low'] = bb.bollinger_lband()
    df['BB_Middle'] = bb.bollinger_mavg()

    rprint("[green]Indicators computed![/green]\n")
    return df


def interpret_signals(df):
    """Read the latest indicator values and generate human-readable signals."""
    latest = df.iloc[-1]  # most recent row
    signals = []

    # RSI Interpretation
    rsi = latest['RSI']
    if rsi > 70:
        signals.append(('RSI', f'{rsi:.1f}', '🔴 OVERBOUGHT', 'Consider selling — price may reverse down'))
    elif rsi < 30:
        signals.append(('RSI', f'{rsi:.1f}', '🟢 OVERSOLD', 'Potential buying opportunity'))
    else:
        signals.append(('RSI', f'{rsi:.1f}', '⚪ NEUTRAL', 'No extreme momentum'))

    # MACD Interpretation
    macd = latest['MACD']
    macd_signal = latest['MACD_Signal']
    if macd > macd_signal:
        signals.append(('MACD', f'{macd:.2f}', '🟢 BULLISH', f'MACD ({macd:.2f}) above signal ({macd_signal:.2f})'))
    else:
        signals.append(('MACD', f'{macd:.2f}', '🔴 BEARISH', f'MACD ({macd:.2f}) below signal ({macd_signal:.2f})'))

    # Moving Average Interpretation
    price = latest['Close']
    sma_20 = latest['SMA_20']
    sma_50 = latest['SMA_50']
    if price > sma_20 > sma_50:
        signals.append(('Trend', f'{price:.2f}', '🟢 UPTREND', 'Price > SMA20 > SMA50 (strong up)'))
    elif price < sma_20 < sma_50:
        signals.append(('Trend', f'{price:.2f}', '🔴 DOWNTREND', 'Price < SMA20 < SMA50 (weak)'))
    else:
        signals.append(('Trend', f'{price:.2f}', '🟡 MIXED', 'No clear trend'))

    # Bollinger Band Position
    if price > latest['BB_High']:
        signals.append(('Bollinger', f'{price:.2f}', '🔴 ABOVE UPPER', 'Extended — pullback likely'))
    elif price < latest['BB_Low']:
        signals.append(('Bollinger', f'{price:.2f}', '🟢 BELOW LOWER', 'Compressed — bounce possible'))
    else:
        signals.append(('Bollinger', f'{price:.2f}', '⚪ WITHIN BANDS', 'Normal volatility range'))

    return signals


def display_analysis(df, symbol, signals):
    """Show everything in a nice format."""
    console = Console()

    # Recent price data
    recent = df.tail(5)[['Date', 'Open', 'High', 'Low', 'Close', 'Volume', 'RSI', 'MACD']]
    table = Table(title=f"{symbol} — Last 5 Days With Indicators", show_lines=False)
    for col in recent.columns:
        table.add_column(col, style="cyan")
    for _, row in recent.iterrows():
        row_data = []
        for col in recent.columns:
            val = row[col]
            if col == 'Date':
                row_data.append(val.strftime('%Y-%m-%d'))
            elif col == 'Volume':
                row_data.append(f"{int(val):,}")
            elif pd.notna(val):
                row_data.append(f"{val:.2f}")
            else:
                row_data.append("—")
        table.add_row(*row_data)
    console.print(table)

    # Signals summary
    signal_table = Table(title=f"\n{symbol} Technical Signals", show_lines=True)
    signal_table.add_column("Indicator", style="cyan")
    signal_table.add_column("Value", style="yellow")
    signal_table.add_column("Signal", style="bold")
    signal_table.add_column("Interpretation", style="white")
    for name, value, signal, interp in signals:
        signal_table.add_row(name, value, signal, interp)
    console.print(signal_table)


if __name__ == "__main__":
    symbol = "NABIL"

    # Step 1: Get history (simulated for now)
    df = generate_realistic_history(symbol, days=180, start_price=1200)

    # Step 2: Compute indicators
    df = add_indicators(df)

    # Step 3: Interpret latest signals
    signals = interpret_signals(df)

    # Step 4: Display
    display_analysis(df, symbol, signals)

    # Step 5: Save for the AI analyzer to use
    output_path = f"data/{symbol}_with_indicators.csv"
    df.to_csv(output_path, index=False)
    rprint(f"\n[green]Saved to {output_path}[/green]")
    rprint("[cyan]Later, when you have real NEPSE historical data, this same code will work on it.[/cyan]")
    