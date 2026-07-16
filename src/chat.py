"""
NEPSE Interactive Chat Agent v2 — Sector-Aware
Ask anything about today's NEPSE market by stock, sector, or instrument type.
Uses classified data with no hallucination.
"""

import os
import sys
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI
from rich import print as rprint
from rich.panel import Panel
from rich.markdown import Markdown
from rich.console import Console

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

def render_stock_table(df, title="Stocks", show_sector=True):
    """Render a Rich table for stock data — instant, scannable, exact."""
    from rich.table import Table

    table = Table(title=title, show_lines=False, header_style="bold cyan")

    # Add columns
    table.add_column("Symbol", style="cyan bold")
    if 'CompanyName' in df.columns:
        table.add_column("Company Name", style="white", max_width=30, overflow="fold")
    table.add_column("LTP (Rs.)", style="yellow", justify="right")
    table.add_column("% Change", justify="right")
    table.add_column("Volume", style="magenta", justify="right")
    if show_sector and 'Sector' in df.columns:
        table.add_column("Sector", style="blue")

    # Add rows
    for _, row in df.iterrows():
        change = row['% Change']
        change_str = f"[green]+{change:.2f}%[/green]" if change > 0 else \
                     f"[red]{change:.2f}%[/red]" if change < 0 else \
                     "[dim]0.00%[/dim]"

        row_data = [str(row['Symbol'])]
        if 'CompanyName' in df.columns:
            row_data.append(str(row.get('CompanyName', row['Symbol'])))
        row_data.extend([
            f"{row['LTP']:.2f}",
            change_str,
            f"{int(row['Qty.']):,}"
        ])
        if show_sector and 'Sector' in df.columns:
            row_data.append(str(row.get('Sector', 'N/A')))

        table.add_row(*row_data)

    console.print(table)

def try_render_direct_table(df, question):
    """
    Check if the query has a clean data answer we can show as a table.
    Returns the filtered DataFrame if we should show it, None otherwise.
    """
    import re
    q = question.lower()

    # Sector + top/bottom + number pattern
    number_match = re.search(r'\b(?:top|best|first|show me)\s+(\d+)\b', q)
    if not number_match:
        number_match = re.search(r'\b(\d+)\s+(?:bank|hydro|micro|insurance|finance|manufactur|hotel|tourism|trading|invest|debent)', q)

    wants_top = any(w in q for w in ['top', 'best', 'gain', 'winner', 'strong'])
    wants_bottom = any(w in q for w in ['worst', 'lose', 'loser', 'fall', 'weak'])
    wants_volume = any(w in q for w in ['volume', 'traded', 'active', 'most traded'])

    sector_data = find_sector(df, q)

    # Case 1: Sector-specific query
    if not sector_data.empty and any(k in q for k in ['hydro', 'bank', 'insurance', 'microfinance', 'finance', 'manufacturing', 'hotel', 'tourism', 'trading', 'investment', 'debenture']):
        limit = int(number_match.group(1)) if number_match else 5

        if wants_bottom:
            return (sector_data.nsmallest(limit, '% Change'), f"{sector_data['Sector'].iloc[0]} — Bottom {limit} Losers")
        elif wants_volume:
            return (sector_data.nlargest(limit, 'Qty.'), f"{sector_data['Sector'].iloc[0]} — Top {limit} By Volume")
        else:  # default = top gainers
            return (sector_data.nlargest(limit, '% Change'), f"{sector_data['Sector'].iloc[0]} — Top {limit} Gainers")

    # Case 2: Market-wide top gainers/losers
    equities = df[df['Type'] == EQUITY]
    limit = int(number_match.group(1)) if number_match else 10

    if wants_top and any(w in q for w in ['gainer', 'gainers', 'up', 'rise', 'bull']):
        return (equities.nlargest(limit, '% Change'), f"Top {limit} Market Gainers")

    if wants_bottom and any(w in q for w in ['loser', 'losers', 'down', 'fall', 'bear']):
        return (equities.nsmallest(limit, '% Change'), f"Top {limit} Market Losers")

    if wants_volume:
        return (equities.nlargest(limit, 'Qty.'), f"Top {limit} Most Traded")

    return None

def load_market_data():
    """Load classified NEPSE data. Falls back to latest if classified doesn't exist."""
    classified_path = "data/nepse_classified.csv"
    latest_path = "data/nepse_latest.csv"

    if os.path.exists(classified_path):
        df = pd.read_csv(classified_path)
        rprint(f"[green]Loaded {len(df)} classified stocks[/green]")
    elif os.path.exists(latest_path):
        df = pd.read_csv(latest_path)
        rprint("[yellow]Using unclassified data. Run sector_scraper.py for full features.[/yellow]")
    else:
        rprint("[red]No data found. Run 'python src/nepse_scraper.py' first.[/red]")
        return None

    # Clean numeric columns
    for col in ['LTP', '% Change', 'Qty.']:
        if col in df.columns:
            df[col] = df[col].astype(str).str.replace(',', '')
            df[col] = pd.to_numeric(df[col], errors='coerce')

    df = df.dropna(subset=['LTP', '% Change'])

    # Add classification if missing
    if 'Sector' not in df.columns:
        df = enrich_dataframe(df)
    # Add company names to the DataFrame
    name_cache = load_company_names()
    if name_cache:
        df = enrich_with_names(df, name_cache)
        rprint(f"[green]Loaded {len(name_cache)} company names[/green]")
    return df


def find_stock(df, symbol):
    """Find a specific stock by exact or partial match."""
    symbol = symbol.upper().strip()
    exact = df[df['Symbol'].str.upper() == symbol]
    if not exact.empty:
        return exact
    return df[df['Symbol'].str.upper().str.contains(symbol)]


def find_sector(df, sector_query):
    """Find stocks matching a sector query."""
    sector_query = sector_query.lower()
    # Check for known sector keywords
    sector_keywords = {
        'hydro': 'Hydropower',
        'power': 'Hydropower',
        'electricity': 'Hydropower',
        'commercial bank': 'Commercial Bank',
        'commercial': 'Commercial Bank',
        'bank': None,  # ambiguous — could be Commercial, Development, or Micro
        'development': 'Development Bank',
        'microfinance': 'Microfinance',
        'micro': 'Microfinance',
        'life insurance': 'Life Insurance',
        'non-life': 'Non-Life Insurance',
        'non life': 'Non-Life Insurance',
        'insurance': None,  # ambiguous
        'finance': 'Finance',
        'manufacturing': 'Manufacturing',
        'hotel': 'Hotels & Tourism',
        'tourism': 'Hotels & Tourism',
        'trading': 'Trading',
        'investment': 'Investment',
        'mutual fund': 'Open-End Mutual Fund',
        'fund': None,  # ambiguous
        'debenture': 'Debenture',
        'bond': 'Debenture',
    }

    for keyword, sector in sector_keywords.items():
        if keyword in sector_query:
            if sector is None:
                # Ambiguous — return all matching sectors
                if 'bank' in keyword:
                    return df[df['Sector'].str.contains('Bank', case=False, na=False)]
                if 'insurance' in keyword:
                    return df[df['Sector'].str.contains('Insurance', case=False, na=False)]
                if 'fund' in keyword:
                    return df[df['Sector'].str.contains('Fund', case=False, na=False)]
            return df[df['Sector'] == sector]

    return pd.DataFrame()


def build_context(df, question):
    """Build the right data context based on the question. Now includes company names."""
    import re
    question_lower = question.lower()

    # Standard columns to include (only those that exist in df)
    def get_cols(df, extra=None):
        base = ['Symbol', 'CompanyName', 'LTP', '% Change', 'Qty.']
        if extra:
            base.extend(extra)
        return [c for c in base if c in df.columns]

    # Step 1: Specific stock symbol query
    for symbol in df['Symbol'].values:
        symbol_lower = symbol.lower()
        pattern = r'\b' + re.escape(symbol_lower) + r'\b'
        if re.search(pattern, question_lower):
            stock_data = find_stock(df, symbol)
            row = stock_data.iloc[0]
            company_name = row.get('CompanyName', symbol)
            return f"""Detailed data for {symbol} ({company_name}):
Type: {row.get('Type', 'N/A')}
Sector: {row.get('Sector', 'N/A')}
{stock_data.to_string(index=False)}"""

    # Step 2: Sector queries
    sector_data = find_sector(df, question_lower)
    sector_keywords_present = any(k in question_lower for k in [
        'hydro', 'bank', 'insurance', 'microfinance', 'finance',
        'manufacturing', 'hotel', 'tourism', 'trading', 'investment', 'debenture'
    ])

    if not sector_data.empty and sector_keywords_present:
        # Detect number in query
        number_match = re.search(r'\b(?:top|best|first|show me)\s+(\d+)\b', question_lower)
        if not number_match:
            number_match = re.search(r'\b(\d+)\s+(?:bank|hydro|micro|insurance|finance|manufactur|hotel|tourism|trading|invest|debent)', question_lower)

        wants_top = any(w in question_lower for w in ['top', 'best', 'gain', 'winner', 'up', 'bull', 'good', 'strong'])
        wants_bottom = any(w in question_lower for w in ['worst', 'lose', 'loser', 'down', 'bear', 'weak', 'fall'])

        limit = int(number_match.group(1)) if number_match else 5

        sector_name = sector_data['Sector'].mode()[0] if not sector_data['Sector'].mode().empty else "matching"
        total = len(sector_data)
        gainers = len(sector_data[sector_data['% Change'] > 0])
        losers = len(sector_data[sector_data['% Change'] < 0])

        cols = get_cols(df, ['Sector'])

        if wants_bottom and not wants_top:
            selected = sector_data.nsmallest(limit, '% Change')[cols]
            return f"""{sector_name} Sector — Top {limit} Losers:
Total in sector: {total} | Gainers: {gainers} | Losers: {losers}

{selected.to_string(index=False)}"""

        elif wants_top and not wants_bottom:
            selected = sector_data.nlargest(limit, '% Change')[cols]
            return f"""{sector_name} Sector — Top {limit} Performers:
Total in sector: {total} | Gainers: {gainers} | Losers: {losers}

{selected.to_string(index=False)}"""

        else:
            top = sector_data.nlargest(limit, '% Change')[cols]
            bottom = sector_data.nsmallest(limit, '% Change')[cols]
            return f"""{sector_name} Sector Overview:
Total stocks: {total} | Gainers: {gainers} | Losers: {losers}

Top {limit} Performers:
{top.to_string(index=False)}

Bottom {limit} Performers:
{bottom.to_string(index=False)}"""

    # Step 3: Market-wide queries
    equities = df[df['Type'] == EQUITY]
    cols = get_cols(df, ['Sector'])

    if any(word in question_lower for word in ['gainer', 'top', 'best', 'winner', 'up']):
        top = equities.nlargest(10, '% Change')[cols]
        return f"Top 10 Gainers (Equities Only):\n{top.to_string(index=False)}"

    elif any(word in question_lower for word in ['loser', 'worst', 'fall', 'drop', 'down', 'decline']):
        bottom = equities.nsmallest(10, '% Change')[cols]
        return f"Top 10 Losers (Equities Only):\n{bottom.to_string(index=False)}"

    elif any(word in question_lower for word in ['volume', 'traded', 'active', 'liquid', 'most traded']):
        volume = equities.nlargest(10, 'Qty.')[cols]
        return f"Top 10 Most Traded Equities:\n{volume.to_string(index=False)}"

    elif any(word in question_lower for word in ['sector', 'sectors', 'category', 'categories']):
        summary_lines = ["Sector Performance Summary:"]
        for sector in equities['Sector'].value_counts().index:
            sector_df = equities[equities['Sector'] == sector]
            avg_change = sector_df['% Change'].mean()
            count = len(sector_df)
            summary_lines.append(f"{sector} ({count}): avg {avg_change:+.2f}%")
        return "\n".join(summary_lines)

    elif any(word in question_lower for word in ['overview', 'market', 'summary', 'today', 'how']):
        total = len(df)
        equity_count = len(equities)
        gainers = len(equities[equities['% Change'] > 0])
        losers = len(equities[equities['% Change'] < 0])
        top3 = equities.nlargest(3, '% Change')[cols].to_string(index=False)
        bottom3 = equities.nsmallest(3, '% Change')[cols].to_string(index=False)

        sector_avg = equities.groupby('Sector')['% Change'].mean().sort_values(ascending=False)
        best_sector = sector_avg.index[0]
        worst_sector = sector_avg.index[-1]

        return f"""Market Overview:
Total instruments: {total}
Equities: {equity_count} ({gainers} up, {losers} down)

Best Sector Today: {best_sector} (avg {sector_avg.iloc[0]:+.2f}%)
Worst Sector Today: {worst_sector} (avg {sector_avg.iloc[-1]:+.2f}%)

Top 3 Gainers:
{top3}

Top 3 Losers:
{bottom3}"""

    # Default fallback
    top5 = equities.nlargest(5, '% Change')[cols].to_string(index=False)
    bottom5 = equities.nsmallest(5, '% Change')[cols].to_string(index=False)
    return f"""Market Snapshot:
Equity Gainers (Top 5):
{top5}

Equity Losers (Top 5):
{bottom5}"""


def chat_with_ai(question, context, history, max_retries=None):
    """Send question + context to AI. Falls back through multiple models if one fails."""
    system_prompt = """You are a friendly NEPSE (Nepal Stock Exchange) market analyst chatbot.
You help users understand today's Nepal stock market using REAL classified data.

Rules:
- Only reference stocks, sectors, and numbers from the data provided
- Use the CompanyName column when introducing a stock — never guess or invent full names
- Format like: "NICA (NIC Asia Bank Ltd.)" or "NABIL (Nabil Bank Limited)"
- Never invent stock symbols or make up prices
- Use Nepali currency: "Rs." not "₹"
- Be concise — answers under 250 words
- Be conversational and friendly
- When discussing stocks, mention their sector for context
- Give proper natural language responses in markdown
- Do NOT output safety tags, metadata, or system messages"""

    messages = [{"role": "system", "content": system_prompt}]

    for msg in history[-6:]:
        messages.append(msg)

    user_message = f"""User's question: {question}

Relevant NEPSE data:
{context}"""

    messages.append({"role": "user", "content": user_message})

    # Debug mode
    if os.getenv("NEPSE_DEBUG") == "1":
        rprint("[dim]--- Debug: Sending to AI ---[/dim]")
        rprint(f"[dim]Context length: {len(user_message)} chars[/dim]")

    # Fallback chain — try each model in order
    models_to_try = [
        "nvidia/nemotron-nano-9b-v2:free",
        "meta-llama/llama-3.3-70b-instruct:free",
        "qwen/qwen3-30b-a3b:free",
        "openrouter/free",  # last resort
    ]

    last_error = None

    for model_name in models_to_try:
        try:
            if os.getenv("NEPSE_DEBUG") == "1":
                rprint(f"[dim]Trying model: {model_name}[/dim]")

            response = client.chat.completions.create(
                model=model_name,
                messages=messages,
                max_tokens=1000
            )
            reply = response.choices[0].message.content or ""
            reply_stripped = reply.strip()

            # Detect garbage
            is_empty = len(reply_stripped) < 20
            has_safety_metadata = "User Safety:" in reply or "Response Safety:" in reply
            is_too_short = len(reply_stripped.split()) < 10

            if is_empty or has_safety_metadata or is_too_short:
                rprint(f"[yellow]Model {model_name.split('/')[-1]} returned bad response, trying next...[/yellow]")
                continue

            # Success!
            if os.getenv("NEPSE_DEBUG") == "1":
                rprint(f"[dim green]Success with {model_name}[/dim green]")
            return reply

        except Exception as e:
            last_error = str(e)
            rprint(f"[yellow]Model {model_name.split('/')[-1]} failed: {e}, trying next...[/yellow]")
            continue

    # All models failed
    return f"All AI models are unavailable right now. Last error: {last_error}\n\nTry again in a minute, or type 'help' to see commands that don't need AI."

def show_help():
    """Show what the chat can do."""
    help_text = """
**What you can ask:**

📊 **By stock symbol**
- `Tell me about NABIL`
- `How is ADBL doing?`
- `What's happening with CORBL?`

🏢 **By sector**
- `Show me hydropower stocks today`
- `Best commercial banks?`
- `Any microfinance moving?`
- `Top manufacturing performers`

📋 **List ALL stocks in a sector**
- `list commercial banks` — shows all 16 banks
- `list hydropower` — shows all 111 hydro stocks
- `list microfinance` — shows all 47 microfinance

📈 **Market analysis**
- `How is the market today?`
- `Top gainers` / `Top losers`
- `Most traded stocks`
- `Sector performance today`
- `Market overview`

**Commands:**
- `help` — show this menu
- `refresh` — fetch latest market data
- `sectors` — list all sectors with performance
- `list <sector>` — full table of stocks in a sector
- `exit` — quit
"""
    rprint(Panel(Markdown(help_text), title="NEPSE Chat Commands", border_style="cyan"))


def show_sectors(df):
    """List all sectors with counts."""
    equities = df[df['Type'] == EQUITY]
    lines = ["**Available NEPSE Sectors:**\n"]
    for sector, count in equities['Sector'].value_counts().items():
        avg = equities[equities['Sector'] == sector]['% Change'].mean()
        emoji = "🟢" if avg > 0 else "🔴" if avg < 0 else "⚪"
        lines.append(f"- {emoji} **{sector}**: {count} stocks (avg {avg:+.2f}% today)")
    rprint(Panel(Markdown("\n".join(lines)), title="NEPSE Sectors", border_style="cyan"))


def main():
    """Main chat loop."""
    rprint(Panel(
        "[bold green]NEPSE AI Chat Agent v2 — Sector-Aware[/bold green]\n\n"
        "Ask about stocks, sectors, or market movements.\n"
        "Type [cyan]help[/cyan] for commands, [cyan]sectors[/cyan] to see all sectors,\n"
        "[cyan]exit[/cyan] to quit.",
        title="🇳🇵 NEPSE AI Chat",
        border_style="green"
    ))

    df = load_market_data()
    if df is None:
        return

    history = []

    while True:
        try:
            rprint("\n[bold cyan]You:[/bold cyan] ", end="")
            question = input().strip()

            if not question:
                continue

            if question.lower() == 'exit':
                rprint("[yellow]Goodbye! Happy trading! 🇳🇵[/yellow]")
                break

            elif question.lower() == 'help':
                show_help()
                continue

            elif question.lower() == 'sectors':
                show_sectors(df)
                continue

            elif question.lower() == 'refresh':
                rprint("[yellow]Refreshing data...[/yellow]")
                from nepse_scraper import fetch_nepse_data
                new_df = fetch_nepse_data()
                if new_df is not None:
                    new_df.to_csv("data/nepse_latest.csv", index=False)
                    df = load_market_data()
                    rprint(f"[green]Refreshed! {len(df)} stocks loaded.[/green]")
                continue
            # New: List all stocks in a sector
            elif question.lower().startswith('list '):
                sector_query = question[5:].strip()
                matches = find_sector(df, sector_query.lower())
                if matches.empty:
                    rprint("[red]No stocks found for that sector[/red]")
                else:
                    sorted_matches = matches.sort_values('% Change', ascending=False)
                    table_data = sorted_matches[['Symbol', 'LTP', '% Change', 'Qty.', 'Sector']].copy()
                    table_data['% Change'] = table_data['% Change'].apply(lambda x: f"{x:+.2f}%")
                    table_data['Qty.'] = table_data['Qty.'].apply(lambda x: f"{int(x):,}")
                    table_data['LTP'] = table_data['LTP'].apply(lambda x: f"{x:.2f}")

                    from rich.table import Table
                    t = Table(title=f"All {len(sorted_matches)} stocks — {sorted_matches['Sector'].iloc[0]}", show_lines=False)
                    for col in table_data.columns:
                        t.add_column(col, style="cyan")
                    for _, row in table_data.iterrows():
                        t.add_row(*[str(v) for v in row])
                    console.print(t)
                continue

            # Check if this query has a clean tabular answer
            table_result = try_render_direct_table(df, question)

            if table_result is not None:
                # Show the table first — instant, exact, scannable
                table_df, table_title = table_result
                render_stock_table(table_df, title=table_title)

                # Then ask AI for a SHORT insight
                context = f"""User asked: {question}
Data shown above:
{table_df.to_string(index=False)}"""

                rprint("[yellow]Getting insight...[/yellow]")
                insight_prompt = "Give me a 2-3 sentence insight about this data. Focus on notable patterns or standouts. Don't repeat the numbers — the user can see them."

                # Save short prompt for this call
                short_history = history + [{"role": "user", "content": insight_prompt}]
                response = chat_with_ai(insight_prompt, context, short_history)

                if response and len(response.strip()) > 20:
                    rprint(Panel(
                        Markdown(response),
                        title="💡 Insight",
                        border_style="magenta"
                    ))

            else:
                # No clean table — fall back to full AI response
                context = build_context(df, question)
                rprint("[yellow]Thinking...[/yellow]")
                response = chat_with_ai(question, context, history)

                rprint(Panel(
                    Markdown(response),
                    title="🤖 NEPSE Agent",
                    border_style="green"
                ))

            history.append({"role": "user", "content": question})
            history.append({"role": "assistant", "content": response})

        except KeyboardInterrupt:
            rprint("\n[yellow]Goodbye! Happy trading! 🇳🇵[/yellow]")
            break
        except Exception as e:
            rprint(f"[red]Error: {e}[/red]")


if __name__ == "__main__":
    main()