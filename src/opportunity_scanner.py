"""
NEPSE Opportunity Scanner v3 — Sector-Aware
Scans equities and ranks opportunities by multi-factor score.
Now supports sector filtering, comparison mode, and uses real company names.

Usage:
    python src/opportunity_scanner.py                    # All sectors
    python src/opportunity_scanner.py --sector bank      # Only banks
    python src/opportunity_scanner.py --sector hydro     # Only hydropower
    python src/opportunity_scanner.py --compare-sectors  # Sector overview
    python src/opportunity_scanner.py --min-volume 5000  # Custom filter
"""

import os
import sys
import argparse
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI
from rich import print as rprint
from rich.table import Table
from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown

sys.path.insert(0, str(Path(__file__).parent))
from stock_classifier import enrich_dataframe, EQUITY
from company_names import load_cache as load_company_names, enrich_with_names

load_dotenv()
api_key = os.getenv("OPENROUTER_API_KEY")

client = OpenAI(
    api_key=api_key,
    base_url="https://openrouter.ai/api/v1"
)

console = Console()


# Model fallback chain (same as chat.py for reliability)
MODELS = [
    "nvidia/nemotron-nano-9b-v2:free",
    "meta-llama/llama-3.3-70b-instruct:free",
    "qwen/qwen3-30b-a3b:free",
    "openrouter/free",
]


def load_and_enrich_data(csv_path="data/nepse_latest.csv"):
    """Load, clean, classify, and add company names to NEPSE data."""
    df = pd.read_csv(csv_path)
    rprint(f"[green]Loaded {len(df)} stocks[/green]")

    for col in ['LTP', '% Change', 'Qty.']:
        if col in df.columns:
            df[col] = df[col].astype(str).str.replace(',', '')
            df[col] = pd.to_numeric(df[col], errors='coerce')

    df = df.dropna(subset=['LTP', '% Change', 'Qty.'])

    # Add classification
    df = enrich_dataframe(df)

    # Add company names
    name_cache = load_company_names()
    if name_cache:
        df = enrich_with_names(df, name_cache)

    return df


def filter_tradeable(df, min_volume=1000, min_price=20, equities_only=True):
    """Filter to genuinely tradeable stocks."""
    filtered = df.copy()

    if equities_only:
        filtered = filtered[filtered['Type'] == EQUITY]

    filtered = filtered[
        (filtered['Qty.'] >= min_volume) &
        (filtered['LTP'] >= min_price)
    ]

    return filtered


def filter_by_sector(df, sector_query):
    """Filter to a specific sector using fuzzy matching."""
    sector_query = sector_query.lower().strip()

    # Sector name aliases for user convenience
    aliases = {
        'bank': 'Commercial Bank',
        'commercial': 'Commercial Bank',
        'commercial bank': 'Commercial Bank',
        'commercial banks': 'Commercial Bank',
        'dev bank': 'Development Bank',
        'development': 'Development Bank',
        'development bank': 'Development Bank',
        'hydro': 'Hydropower',
        'hydropower': 'Hydropower',
        'power': 'Hydropower',
        'micro': 'Microfinance',
        'microfinance': 'Microfinance',
        'life': 'Life Insurance',
        'life insurance': 'Life Insurance',
        'non-life': 'Non-Life Insurance',
        'non life': 'Non-Life Insurance',
        'general insurance': 'Non-Life Insurance',
        'finance': 'Finance',
        'manufacturing': 'Manufacturing',
        'manufactur': 'Manufacturing',
        'hotel': 'Hotels & Tourism',
        'tourism': 'Hotels & Tourism',
        'trading': 'Trading',
        'investment': 'Investment',
    }

    target_sector = aliases.get(sector_query)

    if target_sector:
        result = df[df['Sector'] == target_sector]
    else:
        # Try partial match
        result = df[df['Sector'].str.contains(sector_query, case=False, na=False)]

    return result


def compute_opportunity_scores(df):
    """Score each stock 0-100 by momentum + volume + turnover."""
    df = df.copy()

    # Momentum (0-40 points) — only positive changes
    positive = df['% Change'].clip(lower=0)
    max_positive = positive.max()
    if max_positive > 0:
        df['momentum_score'] = (positive / max_positive) * 40
    else:
        df['momentum_score'] = 0

    # Volume (0-35 points) — percentile rank
    df['volume_score'] = df['Qty.'].rank(pct=True) * 35

    # Turnover (0-25 points) — money moved
    df['turnover'] = df['LTP'] * df['Qty.']
    df['turnover_score'] = df['turnover'].rank(pct=True) * 25

    df['opportunity_score'] = (
        df['momentum_score'] +
        df['volume_score'] +
        df['turnover_score']
    ).round(1)

    return df


def get_top_opportunities(df, n=15):
    """Return top N positive-momentum stocks by opportunity score."""
    gainers = df[df['% Change'] > 0].copy()

    if gainers.empty:
        return pd.DataFrame()

    top = gainers.nlargest(n, 'opportunity_score')

    cols = ['Symbol', 'CompanyName', 'LTP', '% Change', 'Qty.', 'turnover',
            'Sector', 'opportunity_score']
    cols = [c for c in cols if c in top.columns]

    return top[cols].round(1)


def display_top_opportunities(top_df, title="Top Opportunities"):
    """Display ranked opportunities in a nice table."""
    if top_df.empty:
        rprint("[yellow]No opportunities found matching your criteria.[/yellow]")
        return

    table = Table(title=title, show_lines=False, header_style="bold cyan")
    table.add_column("Symbol", style="cyan bold")
    if 'CompanyName' in top_df.columns:
        table.add_column("Company Name", style="white", max_width=25, overflow="fold")
    table.add_column("LTP", style="yellow", justify="right")
    table.add_column("% Chg", style="green", justify="right")
    table.add_column("Volume", style="magenta", justify="right")
    table.add_column("Turnover (Rs.)", style="white", justify="right")
    if 'Sector' in top_df.columns:
        table.add_column("Sector", style="blue", max_width=18, overflow="fold")
    table.add_column("Score", style="bold red", justify="right")

    for _, row in top_df.iterrows():
        row_data = [str(row['Symbol'])]
        if 'CompanyName' in top_df.columns:
            row_data.append(str(row.get('CompanyName', row['Symbol'])))
        row_data.append(f"{row['LTP']:.2f}")
        row_data.append(f"+{row['% Change']:.2f}%")
        row_data.append(f"{int(row['Qty.']):,}")
        row_data.append(f"{int(row['turnover']):,}")
        if 'Sector' in top_df.columns:
            row_data.append(str(row['Sector']))
        row_data.append(f"{row['opportunity_score']:.1f}")
        table.add_row(*row_data)

    console.print(table)


def compare_sectors(df):
    """Compare all sectors — which is bullish, which is bearish today?"""
    equities = df[df['Type'] == EQUITY]

    # Group by sector
    sector_stats = equities.groupby('Sector').agg(
        stocks=('Symbol', 'count'),
        avg_change=('% Change', 'mean'),
        gainers=('% Change', lambda x: (x > 0).sum()),
        losers=('% Change', lambda x: (x < 0).sum()),
        total_volume=('Qty.', 'sum'),
        total_turnover=('LTP', lambda p: (p * equities.loc[p.index, 'Qty.']).sum()),
    ).round(2)

    sector_stats = sector_stats.sort_values('avg_change', ascending=False)

    # Display
    table = Table(title="Sector Performance Today", show_lines=False, header_style="bold cyan")
    table.add_column("Sector", style="cyan bold")
    table.add_column("Stocks", justify="right")
    table.add_column("Avg Change", justify="right")
    table.add_column("Gainers", style="green", justify="right")
    table.add_column("Losers", style="red", justify="right")
    table.add_column("Total Volume", style="magenta", justify="right")
    table.add_column("Total Turnover (Rs.)", style="white", justify="right")

    for sector, row in sector_stats.iterrows():
        avg = row['avg_change']
        avg_str = f"[green]+{avg:.2f}%[/green]" if avg > 0 else \
                  f"[red]{avg:.2f}%[/red]" if avg < 0 else \
                  "[dim]0.00%[/dim]"

        table.add_row(
            str(sector),
            str(int(row['stocks'])),
            avg_str,
            str(int(row['gainers'])),
            str(int(row['losers'])),
            f"{int(row['total_volume']):,}",
            f"{int(row['total_turnover']):,}"
        )

    console.print(table)
    return sector_stats


def get_ai_shortlist(top_df, sector_focus=None):
    """Ask AI to pick best 5 with reasoning, using company names for accuracy."""
    if top_df.empty:
        return None, None

    focus_text = f" focused on the {sector_focus} sector" if sector_focus else ""
    rprint(f"\n[yellow]Asking AI to pick the best 5 opportunities{focus_text}...[/yellow]\n")

    data_text = top_df.to_string(index=False)

    system_prompt = f"""You are an experienced NEPSE trader analyzing today's opportunities{focus_text}.
You receive a pre-scored list of gainers ranked by momentum + volume + turnover.

Rules:
- Only pick from the stocks shown. Never invent symbols.
- Use the full company name from the CompanyName column
- Format like: "NICA (NIC Asia Bank Ltd.)"
- Use "Rs." not "₹"
- Explain WHY each pick was chosen using actual numbers
- Warn about potential traps (extreme % on low volume)
- Keep each pick under 100 words
- Format response in clean markdown"""

    user_prompt = f"""Today's top opportunities from my NEPSE scanner{focus_text}:

{data_text}

Please pick the TOP 5 stocks to watch tomorrow. For each:
1. **Symbol + Full Company Name**
2. **Strongest signal** (momentum? volume? turnover?)
3. **Risk warning** if any
4. **Watchlist strategy**

End with a brief "Portfolio Suggestion" for these 5."""

    for model_name in MODELS:
        try:
            response = client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                max_tokens=2000
            )
            reply = response.choices[0].message.content or ""

            if len(reply.strip()) > 50 and "User Safety:" not in reply:
                return reply, model_name

            rprint(f"[yellow]Model {model_name.split('/')[-1]} returned bad response, trying next...[/yellow]")

        except Exception as e:
            rprint(f"[yellow]Model {model_name.split('/')[-1]} failed: {e}[/yellow]")

    return "AI unavailable. Please try again later.", "none"


def main():
    parser = argparse.ArgumentParser(
        description="NEPSE Opportunity Scanner with sector filtering",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python src/opportunity_scanner.py                       # All sectors
    python src/opportunity_scanner.py --sector bank         # Banks only
    python src/opportunity_scanner.py --sector hydro        # Hydropower
    python src/opportunity_scanner.py --sector microfinance # Microfinance
    python src/opportunity_scanner.py --compare-sectors     # Sector overview
    python src/opportunity_scanner.py --min-volume 5000     # Stricter filter
        """
    )
    parser.add_argument('--sector', type=str, help='Filter to specific sector (e.g., "bank", "hydro", "microfinance")')
    parser.add_argument('--compare-sectors', action='store_true', help='Show sector comparison overview')
    parser.add_argument('--min-volume', type=int, default=1000, help='Minimum volume filter (default: 1000)')
    parser.add_argument('--min-price', type=float, default=20, help='Minimum price filter (default: 20)')
    parser.add_argument('--top-n', type=int, default=15, help='Number of top stocks to show (default: 15)')
    parser.add_argument('--no-ai', action='store_true', help='Skip AI analysis (data only)')

    args = parser.parse_args()

    # Load data
    df = load_and_enrich_data()

    # Sector comparison mode
    if args.compare_sectors:
        rprint(Panel(
            "[bold cyan]NEPSE Sector Performance Overview[/bold cyan]\n"
            "Compare all sectors to spot rotation and opportunities",
            border_style="cyan"
        ))
        compare_sectors(df)
        return

    # Filter tradeable
    df = filter_tradeable(df, min_volume=args.min_volume, min_price=args.min_price)

    # Apply sector filter if requested
    sector_focus = None
    if args.sector:
        original_count = len(df)
        df = filter_by_sector(df, args.sector)
        if df.empty:
            rprint(f"[red]No stocks found for sector '{args.sector}'.[/red]")
            rprint("[yellow]Try: bank, hydro, microfinance, insurance, finance, manufacturing[/yellow]")
            return
        sector_focus = df['Sector'].iloc[0]
        rprint(f"[cyan]Filtered to {len(df)} stocks in [bold]{sector_focus}[/bold] sector (from {original_count} total)[/cyan]")
    else:
        rprint(f"[cyan]Scanning all {len(df)} tradeable equities[/cyan]")

    # Compute scores
    df = compute_opportunity_scores(df)

    # Get top opportunities
    top = get_top_opportunities(df, n=args.top_n)

    if top.empty:
        rprint("[yellow]No positive movers found. Market may be bearish.[/yellow]")
        return

    # Display
    title = f"Top {len(top)} Opportunities"
    if sector_focus:
        title += f" — {sector_focus}"

    display_top_opportunities(top, title=title)

    # Save for reference
    output_path = f"data/opportunities_{sector_focus.lower().replace(' ', '_') if sector_focus else 'all'}.csv"
    top.to_csv(output_path, index=False)
    rprint(f"\n[green]Saved to {output_path}[/green]")

    # AI shortlist unless --no-ai
    if not args.no_ai:
        ai_analysis, model = get_ai_shortlist(top, sector_focus=sector_focus)
        if ai_analysis:
            title_suffix = f" — {sector_focus}" if sector_focus else ""
            rprint(Panel(
                Markdown(ai_analysis),
                title=f"AI Shortlist: Best 5 To Watch{title_suffix} ({model})",
                border_style="magenta"
            ))


if __name__ == "__main__":
    main()