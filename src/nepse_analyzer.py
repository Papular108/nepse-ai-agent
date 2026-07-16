"""
NEPSE AI Analyzer v2
Pre-computes market leaders, then asks AI for smart analysis.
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


def load_and_clean_data(csv_path="data/nepse_latest.csv"):
    """Load NEPSE data and clean it for numerical analysis."""
    try:
        df = pd.read_csv(csv_path)
        rprint(f"[green]Loaded {len(df)} stocks[/green]")
    except FileNotFoundError:
        rprint(f"[red]No data file. Run nepse_scraper.py first.[/red]")
        return None

    numeric_cols = ['LTP', '% Change', 'Open', 'High', 'Low', 'Qty.']
    for col in numeric_cols:
        if col in df.columns:
            df[col] = df[col].astype(str).str.replace(',', '')
            df[col] = pd.to_numeric(df[col], errors='coerce')

    df = df.dropna(subset=['LTP', '% Change'])
    rprint(f"[green]After cleaning: {len(df)} valid stocks[/green]\n")
    return df


def compute_market_leaders(df):
    """Pre-compute the actual top gainers, losers, and most-traded stocks."""
    return {
        "top_gainers": df.nlargest(10, '% Change')[['Symbol', 'LTP', '% Change', 'Qty.']],
        "top_losers": df.nsmallest(10, '% Change')[['Symbol', 'LTP', '% Change', 'Qty.']],
        "highest_volume": df.nlargest(10, 'Qty.')[['Symbol', 'LTP', '% Change', 'Qty.']],
    }


def display_leaders_locally(leaders):
    """Show the computed leaders in the terminal BEFORE asking AI."""
    rprint(Panel(
        leaders['top_gainers'].to_string(index=False),
        title="Top 10 Gainers (verified from CSV)",
        border_style="green"
    ))
    rprint(Panel(
        leaders['top_losers'].to_string(index=False),
        title="Top 10 Losers (verified from CSV)",
        border_style="red"
    ))
    rprint(Panel(
        leaders['highest_volume'].to_string(index=False),
        title="Top 10 Most Traded (verified from CSV)",
        border_style="cyan"
    ))


def analyze_with_ai(leaders, total_stocks):
    """Send pre-computed leaders to AI for interpretation."""
    rprint("\n[yellow]Asking AI to interpret the pre-computed data...[/yellow]\n")

    gainers_text = leaders['top_gainers'].to_string(index=False)
    losers_text = leaders['top_losers'].to_string(index=False)
    volume_text = leaders['highest_volume'].to_string(index=False)

    system_prompt = """You are an expert Nepal Stock Exchange (NEPSE) analyst.
You are given PRE-COMPUTED, VERIFIED data — you do not compute anything yourself.
Your job is to INTERPRET the data and share practical insights.

Rules:
- Only reference stocks and numbers I show you below
- Do NOT invent any stock symbols or percentages
- Focus on interpretation and patterns
- Never give financial advice — only observations
- Format response in clean markdown"""

    user_prompt = f"""Today's NEPSE market data ({total_stocks} total stocks):

## Top 10 Gainers
{gainers_text}

## Top 10 Losers
{losers_text}

## Top 10 Most Traded (by Volume)
{volume_text}

Provide:
1. **Market Mood** — Bullish, bearish, or mixed? Why?
2. **Notable Observations** — Any interesting patterns across gainers/losers/volume?
3. **Volume Signal** — Which gainers have HIGH volume (real confidence)? Which losers have LOW volume (weak signal)?
4. **Practical Takeaway** — One clear observation for a new investor

Keep it concise and specific to the actual data shown."""

    response = client.chat.completions.create(
        model="openrouter/free",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        max_tokens=1500
    )

    return response.choices[0].message.content, response.model


if __name__ == "__main__":
    df = load_and_clean_data()

    if df is not None:
        leaders = compute_market_leaders(df)
        display_leaders_locally(leaders)
        analysis, model = analyze_with_ai(leaders, len(df))
        rprint(Panel(
            Markdown(analysis),
            title=f"AI Interpretation ({model})",
            border_style="magenta"
        ))