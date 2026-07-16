"""
NEPSE Sector Scraper
Fetches sector information for each stock from merolagani.com
Saves results to a JSON cache so we only need to scrape once.

Usage:
    python src/sector_scraper.py           # scrape all unclassified
    python src/sector_scraper.py NABIL     # scrape one specific symbol
    python src/sector_scraper.py --refresh # re-scrape everything (ignore cache)
"""

import os
import sys
import json
import time
import requests
from pathlib import Path
from bs4 import BeautifulSoup
import pandas as pd
from rich import print as rprint
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn

sys.path.insert(0, str(Path(__file__).parent))
from stock_classifier import SECTOR_MAP, enrich_dataframe, EQUITY

# Configuration
CACHE_FILE = "data/sector_cache.json"
BASE_URL = "https://merolagani.com/CompanyDetail.aspx"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9",
    "Accept-Language": "en-US,en;q=0.9",
}
DELAY_BETWEEN_REQUESTS = 2  # seconds - respectful scraping

# Sector name mapping (merolagani names → our clean names)
SECTOR_ALIASES = {
    "commercial bank": "Commercial Bank",
    "commercial banks": "Commercial Bank",
    "development bank": "Development Bank",
    "development banks": "Development Bank",
    "development bank limited": "Development Bank",
    "finance": "Finance",
    "finance company": "Finance",
    "microfinance": "Microfinance",
    "microfinance financial institution": "Microfinance",
    "micro finance": "Microfinance",
    "hydro power": "Hydropower",
    "hydropower": "Hydropower",
    "hydro powers": "Hydropower",
    "hydro power and utility": "Hydropower",
    "life insurance": "Life Insurance",
    "non life insurance": "Non-Life Insurance",
    "non-life insurance": "Non-Life Insurance",
    "manufacturing and processing": "Manufacturing",
    "manufacturing & processing": "Manufacturing",
    "manufacturing": "Manufacturing",
    "hotels": "Hotels & Tourism",
    "hotels and tourism": "Hotels & Tourism",
    "hotel and tourism": "Hotels & Tourism",
    "hotels & tourism": "Hotels & Tourism",
    "tourism": "Hotels & Tourism",
    "trading": "Trading",
    "trading company": "Trading",
    "investment": "Investment",
    "others": "Others",
    # Non-equity types that appeared as sectors
    "mutual fund": "Open-End Mutual Fund",  # will be overridden by instrument_type
    "corporate debentures": "Debenture",
    "corporate debenture": "Debenture",
}


def load_cache():
    """Load previously scraped sector info."""
    if os.path.exists(CACHE_FILE):
        with open(CACHE_FILE) as f:
            return json.load(f)
    return {}


def save_cache(cache):
    """Save scraped sector info to disk."""
    os.makedirs(os.path.dirname(CACHE_FILE), exist_ok=True)
    with open(CACHE_FILE, 'w') as f:
        json.dump(cache, f, indent=2)


def normalize_sector(raw_sector):
    """Convert merolagani sector name to our clean sector name."""
    if not raw_sector:
        return "Unclassified"
    key = raw_sector.lower().strip()
    return SECTOR_ALIASES.get(key, raw_sector.title())


def scrape_single_stock(symbol):
    """Fetch sector info for one stock."""
    try:
        response = requests.get(
            BASE_URL,
            params={"symbol": symbol},
            headers=HEADERS,
            timeout=15
        )
        response.raise_for_status()
    except requests.exceptions.RequestException as e:
        return {"error": str(e)}

    soup = BeautifulSoup(response.text, "lxml")

    # Look for the "Sector" label — merolagani puts it in a table
    # Try multiple possible structures
    sector_raw = None

    # Method 1: Find "Sector" label followed by value
    for label in soup.find_all(text=lambda t: t and 'sector' in t.lower()):
        parent = label.parent
        # Check next sibling or nearby elements
        next_elem = parent.find_next('td') or parent.find_next('span') or parent.find_next('div')
        if next_elem:
            text = next_elem.get_text(strip=True)
            if text and len(text) < 100 and text.lower() != 'sector':
                sector_raw = text
                break

    # Method 2: Look for definition list or specific ID
    if not sector_raw:
        for th in soup.find_all("th"):
            if 'sector' in th.get_text(strip=True).lower():
                td = th.find_next_sibling("td")
                if td:
                    sector_raw = td.get_text(strip=True)
                    break

    # Method 3: Look for "Sub Sector" or category info
    if not sector_raw:
        for pattern in ['sub sector', 'category', 'industry']:
            for label in soup.find_all(text=lambda t: t and pattern in t.lower()):
                parent = label.parent
                text = parent.get_text(strip=True)
                # Try to extract text after the label
                if ':' in text:
                    parts = text.split(':', 1)
                    if len(parts) > 1 and parts[1].strip():
                        sector_raw = parts[1].strip()
                        break
            if sector_raw:
                break

    if not sector_raw:
        return {"error": "Sector not found on page"}

    return {
        "raw_sector": sector_raw,
        "sector": normalize_sector(sector_raw)
    }


def scrape_symbols(symbols, cache, force_refresh=False):
    """Scrape sector info for a list of symbols with progress bar."""
    to_scrape = symbols if force_refresh else [s for s in symbols if s not in cache]

    if not to_scrape:
        rprint("[green]All symbols already cached! Use --refresh to re-scrape.[/green]")
        return cache

    rprint(f"[yellow]Scraping {len(to_scrape)} symbols (2-second delay each — {len(to_scrape)*2} seconds total)[/yellow]")
    rprint(f"[cyan]Skipping {len(symbols) - len(to_scrape)} already-cached symbols[/cyan]\n")

    failed = []

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("[cyan]{task.completed}/{task.total}[/cyan]"),
        TimeElapsedColumn(),
    ) as progress:

        task = progress.add_task("Scraping sectors...", total=len(to_scrape))

        for symbol in to_scrape:
            progress.update(task, description=f"Fetching {symbol}...")

            result = scrape_single_stock(symbol)

            if "error" in result:
                failed.append((symbol, result["error"]))
                cache[symbol] = {"sector": "Unclassified", "error": result["error"]}
            else:
                cache[symbol] = result

            # Save cache periodically (every 10 stocks)
            if len(cache) % 10 == 0:
                save_cache(cache)

            progress.advance(task)
            time.sleep(DELAY_BETWEEN_REQUESTS)

    save_cache(cache)

    # Report failures
    if failed:
        rprint(f"\n[yellow]Could not classify {len(failed)} symbols:[/yellow]")
        for symbol, error in failed[:10]:
            rprint(f"  [red]{symbol}[/red]: {error}")
        if len(failed) > 10:
            rprint(f"  [dim]... and {len(failed)-10} more[/dim]")

    return cache


def apply_scraped_sectors(df, cache):
    """Update DataFrame with scraped sector info."""
    df = df.copy()

    def get_sector(row):
        symbol = row['Symbol']
        # Manual list always wins (higher confidence)
        if symbol in SECTOR_MAP:
            return SECTOR_MAP[symbol]
        # Otherwise check scraped cache
        if symbol in cache and "sector" in cache[symbol]:
            return cache[symbol]["sector"]
        return row.get('Sector', 'Unclassified')

    # Only update equities (non-equity types stay as their instrument name)
    equity_mask = df['Type'] == EQUITY
    df.loc[equity_mask, 'Sector'] = df.loc[equity_mask].apply(get_sector, axis=1)

    return df


def main():
    # Parse args
    force_refresh = "--refresh" in sys.argv
    specific_symbol = None
    for arg in sys.argv[1:]:
        if not arg.startswith("--"):
            specific_symbol = arg.upper()
            break

    # Load data
    try:
        df = pd.read_csv("data/nepse_latest.csv")
        df['LTP'] = pd.to_numeric(
            df['LTP'].astype(str).str.replace(',', ''),
            errors='coerce'
        )
    except FileNotFoundError:
        rprint("[red]No data. Run: python src/nepse_scraper.py[/red]")
        return

    # Classify by instrument type first
    df = enrich_dataframe(df)

    # Load cache
    cache = load_cache()
    rprint(f"[cyan]Cache has {len(cache)} previously scraped symbols[/cyan]")

    # Decide what to scrape
    if specific_symbol:
        symbols_to_scrape = [specific_symbol]
    else:
        # Only unclassified equities
        unclassified = df[
            (df['Type'] == EQUITY) &
            (df['Sector'] == "Unclassified")
        ]['Symbol'].tolist()
        symbols_to_scrape = unclassified

        if not symbols_to_scrape and not force_refresh:
            rprint("[green]All equities are already classified![/green]")
            return

    # Scrape
    cache = scrape_symbols(symbols_to_scrape, cache, force_refresh)

    # Apply results to DataFrame
    df = apply_scraped_sectors(df, cache)

    # Save enriched data
    df.to_csv("data/nepse_classified.csv", index=False)
    rprint(f"\n[green]Saved to data/nepse_classified.csv[/green]")

    # Show updated summary
    equities = df[df['Type'] == EQUITY]
    rprint(f"\n[cyan]═══ Updated Sector Breakdown ═══[/cyan]")
    for sector, count in equities['Sector'].value_counts().items():
        color = "yellow" if sector == "Unclassified" else "green"
        rprint(f"  [{color}]{sector}:[/{color}] {count}")


if __name__ == "__main__":
    main()