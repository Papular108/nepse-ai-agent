"""
NEPSE Opportunity Scanner v2
Uses only verified reliable columns (Symbol, LTP, % Change, Volume).
Ranks stocks by a clean momentum + volume score.
"""

import os
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
from rich import print as rprint
from rich.table import Table
from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown

load_dotenv()
api_key = os.getenv("OPENROUTER_API_KEY")

client = OpenAI(
    api_key=api_key,
    base_url="https://openrouter.ai/api/v1"
)


def load_and_clean(csv_path="data/nepse_latest.csv"):
    """Load NEPSE data and clean the reliable columns."""
    df = pd.read_csv(csv_path)
    rprint(f"[green]Loaded {len(df)} stocks[/green]")

    for col in ['LTP', '% Change', 'Qty.']:
        if col in df.columns:
            df[col] = df[col].astype(str).str.replace(',', '')
            df[col] = pd.to_numeric(df[col], errors='coerce')

    df = df.dropna(subset=['LTP', '% Change', 'Qty.'])
    rprint(f"[green]After cleaning: {len(df)} valid stocks[/green]")
    return df


def filter_tradeable(df, min_volume=1000, min_price=20):
    """Keep only stocks with real volume and reasonable price."""
    filtered = df[
        (df['Qty.'] >= min_volume) &
        (df['LTP'] >= min_price)
    ].copy()
    rprint(f"[cyan]Filtered to {len(filtered)} tradeable stocks (volume >= {min_volume}, price >= {min_price})[/cyan]")
    return filtered


def compute_opportunity_scores(df):
    """
    Score each stock 0-100 based on:
    - Positive momentum (% Change gainers)
    - Volume strength (rank within market)
    - Turnover value (LTP * Qty — bigger = institutional interest)
    """
    df = df.copy()

    # Factor 1: Momentum — 0 to 40 points (only positive changes)
    positive_changes = df['% Change'].clip(lower=0)
    max_positive = positive_changes.max()
    if max_positive > 0:
        df['momentum_score'] = (positive_changes / max_positive) * 40
    else:
        df['momentum_score'] = 0

    # Factor 2: Volume Strength — 0 to 35 points
    df['volume_score'] = df['Qty.'].rank(pct=True) * 35

    # Factor 3: Turnover Value (money moved) — 0 to 25 points
    df['turnover'] = df['LTP'] * df['Qty.']
    df['turnover_score'] = df['turnover'].rank(pct=True) * 25

    # Total (max ~100)
    df['opportunity_score'] = (
        df['momentum_score'] +
        df['volume_score'] +
        df['turnover_score']
    ).round(1)

    return df


def get_top_opportunities(df, n=15):
    """Return top N stocks by opportunity score, only positive movers."""
    gainers = df[df['% Change'] > 0].copy()
    top = gainers.nlargest(n, 'opportunity_score')
    top = top[[
        'Symbol', 'LTP', '% Change', 'Qty.', 'turnover',
        'opportunity_score', 'momentum_score', 'volume_score', 'turnover_score'
    ]].round(1)
    return top


def display_top_opportunities(top_df):
    """Display the ranked opportunities nicely."""
    console = Console()
    table = Table(title=f"Top {len(top_df)} Opportunities (Positive Movers Only)", show_lines=False)
    table.add_column("Symbol", style="cyan bold")
    table.add_column("LTP", style="yellow", justify="right")
    table.add_column("% Chg", style="green", justify="right")
    table.add_column("Volume", style="magenta", justify="right")
    table.add_column("Turnover (Rs)", style="white", justify="right")
    table.add_column("Score", style="bold red", justify="right")

    for _, row in top_df.iterrows():
        table.add_row(
            str(row['Symbol']),
            f"{row['LTP']:.2f}",
            f"+{row['% Change']:.2f}%",
            f"{int(row['Qty.']):,}",
            f"{int(row['turnover']):,}",
            f"{row['opportunity_score']:.1f}"
        )

    console.print(table)


def get_ai_shortlist(top_df):
    """Ask AI to pick the best 5 with reasoning."""
    if top_df.empty:
        rprint("[red]No opportunities to analyze — market may be flat or bearish today.[/red]")
        return None, None

    rprint("\n[yellow]Asking AI to pick the best 5 opportunities...[/yellow]\n")

    data_text = top_df.to_string(index=False)

    system_prompt = """You are an experienced NEPSE trader analyzing today's top opportunities.
You receive a pre-scored list of gainers ranked by momentum + volume + turnover.

Rules:
- Only pick from the stocks shown. Never invent symbols.
- Explain WHY each pick was chosen using actual numbers
- Use Nepali currency notation: "Rs." not "₹"
- Turnover in crores: format like "Rs. 10.6 crore" not "10cr"
- Consider both potential gain AND risk
- Warn about stocks that look like potential traps
- Keep each stock analysis under 100 words to fit all 5 picks
- Format response in clean markdown"""

    user_prompt = f"""Today's top opportunities from my NEPSE scanner:

{data_text}

Column meanings:
- LTP: Last Traded Price (Rs.)
- % Chg: Price gain today
- Volume: Shares traded
- Turnover: Money value traded (Rs.)
- Score: My opportunity score (0-100)
- momentum_score / volume_score / turnover_score: Component scores

Please pick the TOP 5 stocks to watch tomorrow. For each:
1. **Symbol and rank rationale**
2. **Strongest signal** (momentum? volume? turnover?)
3. **Risk warning** if any
4. **Watchlist strategy** — how would you monitor it tomorrow?

End with a "Portfolio Allocation" section — how to split attention among the 5."""

    response = client.chat.completions.create(
        model="openrouter/free",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        max_tokens=2500
    )

    return response.choices[0].message.content, response.model


if __name__ == "__main__":
    df = load_and_clean()
    df = filter_tradeable(df, min_volume=1000, min_price=20)
    df = compute_opportunity_scores(df)
    top = get_top_opportunities(df, n=15)

    if not top.empty:
        display_top_opportunities(top)
        top.to_csv("data/top_opportunities.csv", index=False)
        rprint(f"\n[green]Saved to data/top_opportunities.csv[/green]")

        ai_analysis, model = get_ai_shortlist(top)
        if ai_analysis:
            rprint(Panel(
                Markdown(ai_analysis),
                title=f"AI Shortlist: Tomorrow's 5 To Watch ({model})",
                border_style="magenta"
            ))
    else:
        rprint("[red]No positive movers found today. Market may be bearish.[/red]")