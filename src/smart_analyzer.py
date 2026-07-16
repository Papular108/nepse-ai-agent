"""
Smart AI Analyzer
Feeds indicator signals to the AI for professional interpretation.
This is what real algo traders do — code computes indicators,
AI provides the human-language reasoning.
"""

import os
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
from rich import print as rprint
from rich.panel import Panel
from rich.markdown import Markdown

load_dotenv()
api_key = os.getenv("OPENROUTER_API_KEY")

client = OpenAI(
    api_key=api_key,
    base_url="https://openrouter.ai/api/v1"
)


def load_stock_with_indicators(symbol="NABIL"):
    """Load the pre-computed indicator data."""
    path = f"data/{symbol}_with_indicators.csv"
    try:
        df = pd.read_csv(path)
        df['Date'] = pd.to_datetime(df['Date'])
        rprint(f"[green]Loaded {len(df)} days of {symbol} data with indicators[/green]")
        return df
    except FileNotFoundError:
        rprint(f"[red]No indicator file found. Run indicators.py first.[/red]")
        return None


def build_signal_summary(df, symbol):
    """Extract the latest 10 days for the AI to analyze."""
    recent = df.tail(10)
    latest = df.iloc[-1]

    # Build a clean text summary for the AI
    summary = f"""
STOCK: {symbol}
Analysis Date: {latest['Date'].strftime('%Y-%m-%d')}
Current Price (LTP): Rs. {latest['Close']:.2f}

CURRENT INDICATOR VALUES:
- RSI (14-day): {latest['RSI']:.2f}
- MACD: {latest['MACD']:.2f}
- MACD Signal: {latest['MACD_Signal']:.2f}
- MACD Histogram: {latest['MACD_Diff']:.2f}
- SMA 20-day: {latest['SMA_20']:.2f}
- SMA 50-day: {latest['SMA_50']:.2f}
- EMA 20-day: {latest['EMA_20']:.2f}
- Bollinger Upper: {latest['BB_High']:.2f}
- Bollinger Lower: {latest['BB_Low']:.2f}

LAST 10 DAYS OF PRICE + RSI + MACD:
{recent[['Date', 'Close', 'Volume', 'RSI', 'MACD', 'MACD_Signal']].to_string(index=False)}
"""
    return summary


def get_ai_analysis(signal_summary, symbol):
    """Ask the AI for professional analysis."""
    rprint(f"\n[yellow]Asking AI for professional analysis of {symbol}...[/yellow]\n")

    system_prompt = """You are a senior NEPSE technical analyst with 15 years of experience.
You receive pre-computed indicator data. Your job is INTERPRETATION only.

Guidelines:
- Use only the numbers I show you. Don't invent values.
- Give a clear BUY / HOLD / SELL / WAIT recommendation.
- Explain WHY using the specific indicators.
- Note any warning signs (like RSI approaching 70, momentum divergence).
- Format response in clean markdown with bold headers.
- Keep it under 500 words. No fluff.
- End with a 1-line "Bottom Line" verdict."""

    user_prompt = f"""Please analyze this stock and give me a professional trading opinion:

{signal_summary}

Provide:
1. **Trend Analysis** — where is the stock going?
2. **Momentum Assessment** — is momentum strengthening or weakening?
3. **Risk Warnings** — anything to worry about?
4. **Recommendation** — Buy / Hold / Sell / Wait for pullback? Why?
5. **Bottom Line** — one sentence verdict"""

    response = client.chat.completions.create(
        model="openrouter/free",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        max_tokens=1200
    )

    return response.choices[0].message.content, response.model


if __name__ == "__main__":
    symbol = "NABIL"

    df = load_stock_with_indicators(symbol)

    if df is not None:
        summary = build_signal_summary(df, symbol)

        # Show what we're sending to the AI (for transparency)
        rprint(Panel(summary, title="Data Sent To AI", border_style="cyan"))

        # Get AI analysis
        analysis, model = get_ai_analysis(summary, symbol)

        # Display AI's professional interpretation
        rprint(Panel(
            Markdown(analysis),
            title=f"Professional AI Analysis ({model})",
            border_style="magenta"
        ))