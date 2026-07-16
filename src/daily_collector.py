"""
NEPSE Daily Data Collector
Intelligently collects daily NEPSE snapshots for building historical price data.

Features:
- Skips weekends (NEPSE closed Fri/Sat)
- Skips if today's file already exists
- Validates data quality
- Logs every run
- Builds history in data/history/YYYY-MM-DD.csv
"""

import os
import sys
import logging
from datetime import datetime
from pathlib import Path

# Make sure Python can find our other modules
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))
from nepse_scraper import fetch_nepse_data
from rich import print as rprint

# --- Setup logging ---
LOG_FILE = "data/collector.log"
os.makedirs("data", exist_ok=True)
os.makedirs("data/history", exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s',
    handlers=[
        logging.FileHandler(LOG_FILE),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def is_nepse_trading_day(date=None):
    """
    NEPSE is open Sunday-Thursday, closed Friday-Saturday.
    (Note: Nepal's weekend is Fri-Sat, not Sat-Sun!)
    """
    if date is None:
        date = datetime.now()

    # Python's weekday: Monday=0, Sunday=6
    # NEPSE closed: Friday (4) and Saturday (5)
    return date.weekday() not in [4, 5]


def get_snapshot_path(date=None):
    """Path where today's snapshot should be saved."""
    if date is None:
        date = datetime.now()
    return f"data/history/{date.strftime('%Y-%m-%d')}.csv"


def already_collected_today():
    """Check if today's data has already been saved."""
    return os.path.exists(get_snapshot_path())


def validate_data(df):
    """Sanity check: is the scraped data reasonable?"""
    if df is None or df.empty:
        return False, "DataFrame is empty"

    if len(df) < 100:
        return False, f"Only {len(df)} stocks — expected 200+. Market may be closed."

    if 'Symbol' not in df.columns or 'LTP' not in df.columns:
        return False, f"Missing critical columns. Got: {list(df.columns)}"

    return True, f"Valid: {len(df)} stocks"


def collect_today():
    """Main collection function. Returns True if successful."""
    today = datetime.now()
    logger.info(f"=== Collection run: {today.strftime('%Y-%m-%d %H:%M:%S')} ===")

    # Check 1: Is it a trading day?
    if not is_nepse_trading_day():
        logger.info(f"Skipping — {today.strftime('%A')} is not a NEPSE trading day")
        rprint(f"[yellow]Today ({today.strftime('%A')}) is a weekend. NEPSE closed.[/yellow]")
        return False

    # Check 2: Already collected today?
    if already_collected_today():
        logger.info(f"Already collected for {today.strftime('%Y-%m-%d')} — skipping")
        rprint(f"[cyan]Today's data already saved. Skipping.[/cyan]")
        return False

    # Check 3: Fetch data
    logger.info("Fetching NEPSE data...")
    rprint("[yellow]Fetching NEPSE data...[/yellow]")

    try:
        df = fetch_nepse_data()
    except Exception as e:
        logger.error(f"Scraper failed: {e}")
        rprint(f"[red]Scraper failed: {e}[/red]")
        return False

    # Check 4: Validate what we got
    is_valid, msg = validate_data(df)
    if not is_valid:
        logger.error(f"Validation failed: {msg}")
        rprint(f"[red]Data invalid: {msg}[/red]")
        return False

    logger.info(msg)

    # Check 5: Save with timestamp
    snapshot_path = get_snapshot_path()
    df['collected_at'] = today.strftime('%Y-%m-%d %H:%M:%S')
    df.to_csv(snapshot_path, index=False)

    logger.info(f"Saved snapshot to {snapshot_path}")
    rprint(f"[green]Saved {len(df)} stocks → {snapshot_path}[/green]")

    return True


def collection_stats():
    """Show progress toward having enough history for indicators."""
    history_dir = Path("data/history")
    if not history_dir.exists():
        return

    files = sorted(history_dir.glob("*.csv"))
    total = len(files)

    rprint(f"\n[cyan]════════ Collection Progress ════════[/cyan]")
    rprint(f"[cyan]Total trading days collected:[/cyan] {total}")

    if files:
        oldest = files[0].stem
        newest = files[-1].stem
        rprint(f"[cyan]Date range:[/cyan] {oldest} → {newest}")

    # Progress indicators toward indicators-ready status
    milestones = [
        (14, "RSI-ready (14 days)"),
        (20, "SMA-20 ready"),
        (26, "MACD-ready"),
        (50, "SMA-50 ready"),
        (200, "Full technical analysis"),
    ]

    rprint(f"\n[cyan]Milestones:[/cyan]")
    for target, label in milestones:
        if total >= target:
            rprint(f"  [green]✓ {label}[/green]")
        else:
            days_left = target - total
            rprint(f"  [yellow]○ {label} — {days_left} more days needed[/yellow]")


if __name__ == "__main__":
    success = collect_today()
    collection_stats()

    if success:
        rprint("\n[green]✓ Collection complete for today[/green]")
    else:
        rprint("\n[yellow]No new data collected this run[/yellow]")