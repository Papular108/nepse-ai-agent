"""
NEPSE Data Scraper
Fetches live stock data from merolagani.com
"""

import requests
from bs4 import BeautifulSoup
import pandas as pd
from rich import print as rprint
from rich.table import Table
from rich.console import Console

NEPSE_URL = "https://merolagani.com/LatestMarket.aspx"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120.0.0.0 Safari/537.36"
}


def fetch_nepse_data():
    """Scrapes live NEPSE data and returns a pandas DataFrame."""
    rprint("[yellow]Fetching NEPSE data from merolagani.com...[/yellow]")

    try:
        response = requests.get(NEPSE_URL, headers=HEADERS, timeout=15)
        response.raise_for_status()
    except requests.exceptions.RequestException as e:
        rprint(f"[red]Network error: {e}[/red]")
        return None

    soup = BeautifulSoup(response.text, "lxml")
    table = soup.find("table", {"class": "table"})

    if not table:
        rprint("[red]Could not find data table.[/red]")
        return None

    header_row = table.find("tr")
    raw_headers = [th.text.strip() for th in header_row.find_all("th")]

    rows = []
    for tr in table.find_all("tr")[1:]:
        cells = [td.text.strip() for td in tr.find_all("td")]
        if cells:
            rows.append(cells)

    if not rows:
        rprint("[red]No data rows found.[/red]")
        return None

    actual_col_count = len(rows[0])
    rprint(f"[cyan]Detected {actual_col_count} columns in data rows[/cyan]")
    rprint(f"[cyan]Table has {len(raw_headers)} header cells[/cyan]")

    if len(raw_headers) != actual_col_count:
        rprint(f"[yellow]Adjusting column headers to match data...[/yellow]")
        clean_headers = [h for h in raw_headers if h]
        if len(clean_headers) == actual_col_count:
            headers = clean_headers
        else:
            headers = [f"Col_{i+1}" for i in range(actual_col_count)]
    else:
        headers = raw_headers

    df = pd.DataFrame(rows, columns=headers)
    rprint(f"[green]Success! Scraped {len(df)} stocks.[/green]\n")
    return df


def display_top_stocks(df, n=10):
    """Displays top N stocks in a nice terminal table."""
    if df is None or df.empty:
        rprint("[red]No data to display[/red]")
        return

    console = Console()
    table = Table(title=f"Top {n} NEPSE Stocks (Live)", show_lines=False)

    for col in df.columns:
        table.add_column(str(col), style="cyan")

    for _, row in df.head(n).iterrows():
        table.add_row(*[str(v) for v in row])

    console.print(table)


if __name__ == "__main__":
    df = fetch_nepse_data()

    if df is not None:
        display_top_stocks(df, n=10)
        rprint(f"\n[cyan]Total stocks:[/cyan] {len(df)}")
        rprint(f"[cyan]Columns:[/cyan] {list(df.columns)}")

        df.to_csv("data/nepse_latest.csv", index=False)
        rprint("[green]Data saved to data/nepse_latest.csv[/green]")