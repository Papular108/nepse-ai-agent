"""
NEPSE Company Name Scraper
Builds a Symbol -> Full Company Name dictionary from merolagani.com
Uses the same cache approach as sector scraper.
"""

import os
import json
import time
import requests
from pathlib import Path
from bs4 import BeautifulSoup
import pandas as pd
from rich import print as rprint
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn

CACHE_FILE = "data/company_names.json"
BASE_URL = "https://merolagani.com/CompanyDetail.aspx"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9",
}
DELAY = 2  # seconds between requests


def load_cache():
    """Load the company name cache."""
    if os.path.exists(CACHE_FILE):
        with open(CACHE_FILE) as f:
            return json.load(f)
    return {}


def save_cache(cache):
    """Save the cache to disk."""
    os.makedirs(os.path.dirname(CACHE_FILE), exist_ok=True)
    with open(CACHE_FILE, 'w') as f:
        json.dump(cache, f, indent=2)


def scrape_company_name(symbol):
    """Fetch the full company name for one symbol."""
    try:
        response = requests.get(
            BASE_URL,
            params={"symbol": symbol},
            headers=HEADERS,
            timeout=15
        )
        response.raise_for_status()
    except requests.exceptions.RequestException as e:
        return None

    soup = BeautifulSoup(response.text, "lxml")

    # Method 1: Page title often has company name
    title = soup.find("title")
    if title and title.text:
        title_text = title.text.strip()
        # Merolagani title format: "SYMBOL - Full Company Name | Mero Lagani"
        if " - " in title_text and "|" in title_text:
            parts = title_text.split(" - ", 1)[1].split(" | ")[0]
            if parts and len(parts) > 3:
                return parts.strip()

    # Method 2: Look for h1/h2 with company name
    for tag in ['h1', 'h2', 'h3']:
        h = soup.find(tag)
        if h and h.text:
            text = h.text.strip()
            if len(text) > 5 and symbol.upper() in text.upper():
                # Remove the symbol part
                cleaned = text.replace(symbol, "").replace(symbol.upper(), "").strip(" -–—:")
                if cleaned and len(cleaned) > 3:
                    return cleaned

    # Method 3: Find "Company Name" label
    for label in soup.find_all(string=lambda t: t and 'company name' in t.lower()):
        parent = label.parent
        next_td = parent.find_next('td')
        if next_td:
            name = next_td.get_text(strip=True)
            if name and len(name) > 3:
                return name

    return None


def scrape_all(symbols, force_refresh=False):
    """Scrape company names for all symbols."""
    cache = load_cache()
    to_scrape = symbols if force_refresh else [s for s in symbols if s not in cache]

    if not to_scrape:
        rprint("[green]All symbols already cached![/green]")
        return cache

    rprint(f"[yellow]Scraping {len(to_scrape)} company names (approx {len(to_scrape)*2} seconds)[/yellow]")
    rprint(f"[cyan]Skipping {len(symbols) - len(to_scrape)} already-cached symbols[/cyan]\n")

    failed = []

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("[cyan]{task.completed}/{task.total}[/cyan]"),
        TimeElapsedColumn(),
    ) as progress:

        task = progress.add_task("Scraping names...", total=len(to_scrape))

        for symbol in to_scrape:
            progress.update(task, description=f"Fetching {symbol}...")

            name = scrape_company_name(symbol)

            if name:
                cache[symbol] = name
            else:
                cache[symbol] = symbol  # fallback: use symbol as name
                failed.append(symbol)

            # Save cache every 10 stocks
            if len(cache) % 10 == 0:
                save_cache(cache)

            progress.advance(task)
            time.sleep(DELAY)

    save_cache(cache)

    if failed:
        rprint(f"\n[yellow]Could not fetch names for {len(failed)} symbols[/yellow]")
        if len(failed) < 20:
            rprint(f"[dim]{', '.join(failed)}[/dim]")

    return cache


def get_name(symbol, cache=None):
    """Get the full company name for a symbol, with fallback to symbol."""
    if cache is None:
        cache = load_cache()
    return cache.get(symbol, symbol)


def enrich_with_names(df, cache=None):
    """Add a 'CompanyName' column to the DataFrame."""
    if cache is None:
        cache = load_cache()
    df = df.copy()
    df['CompanyName'] = df['Symbol'].apply(lambda s: cache.get(s, s))
    return df


if __name__ == "__main__":
    import sys

    force_refresh = "--refresh" in sys.argv

    # Load symbol list from today's data
    try:
        df = pd.read_csv("data/nepse_latest.csv")
        symbols = df['Symbol'].tolist()
    except FileNotFoundError:
        rprint("[red]No data. Run nepse_scraper.py first.[/red]")
        exit()

    # Scrape
    cache = scrape_all(symbols, force_refresh)

    # Show sample results
    rprint(f"\n[green]Total cached names: {len(cache)}[/green]")
    rprint("\n[cyan]═══ Sample Results ═══[/cyan]")
    for symbol in list(cache.keys())[:15]:
        rprint(f"  [yellow]{symbol}[/yellow] → {cache[symbol]}")