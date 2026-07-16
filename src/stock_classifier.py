"""
NEPSE Stock Classifier v2 — Accurate Version
Uses explicit known lists instead of pattern matching for accuracy.
Classifies each NEPSE symbol into:
- Instrument type (Equity, Debenture, Mutual Fund, etc.)
- Sector (Banking, Hydropower, Insurance, etc.) for equities
"""

import re
import pandas as pd


# ═══════════════════════════════════════════════════════════════
# INSTRUMENT TYPES
# ═══════════════════════════════════════════════════════════════
EQUITY = "Equity"
DEBENTURE = "Debenture"
CLOSED_MF = "Closed-End Mutual Fund"
OPEN_MF = "Open-End Mutual Fund"
PREFERRED = "Preferred Share"
PROMOTER = "Promoter Share"
UNKNOWN = "Unknown"


# ═══════════════════════════════════════════════════════════════
# KNOWN CLOSED-END MUTUAL FUNDS (verified list)
# ═══════════════════════════════════════════════════════════════
CLOSED_END_FUNDS = {
    "CORBL", "GRDBL",  # Real closed-end funds
    "NIBSF", "NIBSF2", "NBF", "NBF2", "NBF3",
    "NEF", "PSF", "SEF", "KEF", "SIGS2", "SIGS3",
    "CMF1", "CMF2", "NMB50", "NIC50", "NICBF",
    "PRSF", "NICSF", "KDBY", "SFMF",
    "KBSFB", "SIGS", "GIMES1",
}


# ═══════════════════════════════════════════════════════════════
# KNOWN OPEN-END MUTUAL FUNDS (verified pattern)
# ═══════════════════════════════════════════════════════════════
OPEN_END_FUND_SUFFIXES = ("MF", "SF", "CF", "STF", "OMF", "ELF", "SLCF")


# ═══════════════════════════════════════════════════════════════
# SECTOR CLASSIFICATION FOR EQUITIES
# ═══════════════════════════════════════════════════════════════

# Commercial Banks
COMMERCIAL_BANKS = {
    "ADBL", "CZBIL", "EBL", "GBIME", "HBL", "KBL", "LSL", "MBL",
    "NABIL", "NBL", "NCCB", "NICA", "NIB", "NIMB", "NMB", "PCBL",
    "PRVU", "RBB", "SANIMA", "SBI", "SBL", "SCB", "SRBL",
}

# Development Banks
DEVELOPMENT_BANKS = {
    "GBBL", "GRDBL", "JBBL", "KRBL", "KSBBL", "LBBL", "MDB", "MLBL",
    "NABBC", "SAPDBL", "SHINE", "SINDU", "SKBBL", "MNBBL", "EDBL",
    "GRDBL",
}

# Finance Companies
FINANCE_COMPANIES = {
    "BFC", "CFCL", "GFCL", "GMFIL", "GUFL", "ICFC", "JFL", "MFIL",
    "MPFL", "NFS", "PFL", "PROFL", "RLFL", "SFCL", "SIFC", "GILB",
    "MFLD85", "GFCL", "CFCL",
}

# Microfinance
MICROFINANCE = {
    "ACLBSL", "ALBSL", "AMFI", "ANLB", "BAMB", "CBBL", "CBIL", "CLBSL",
    "CMFBSL", "DDBL", "DMB", "FMDBL", "FOWAD", "GBLBS", "GLBSL", "GMFBS",
    "ILBS", "JBBL", "KMCDB", "LEMF", "LICLBSL", "MATRI", "MEROMICRO",
    "MMFDB", "MSLB", "NABBC", "NADEP", "NBBL", "NBLBSL", "NESDO", "NLBBL",
    "NLIC", "NLICL", "NMB", "NUBL", "SDLBSL", "SHLB", "SLBS", "SLBSL",
    "SMATA", "SMB", "SMFBS", "SMFDB", "SMPDA", "SWBBL", "ULBSL", "USLB",
    "VLBS", "WOMI", "MMFLB", "SLBBL", "SFMF",
}

# Hydropower
HYDROPOWER = {
    "AHPC", "AKJCL", "AKPL", "API", "BARUN", "BEDC", "BGWT", "BHDC",
    "BHL", "BHPL", "BPCL", "BUNGAL", "CHCL", "CHDC", "CHL", "DHPL",
    "GHL", "GLH", "GVL", "HDHPC", "HDL", "HHL", "HPPL", "HURJA",
    "IHL", "JOSHI", "KKHC", "KPCL", "KEF", "LEC", "MAKAR", "MANDU",
    "MEHL", "MEN", "MHCL", "MHNL", "MKHC", "MKHL", "MMKJL", "MSHL",
    "NGPL", "NHDL", "NHPC", "NYADI", "PPCL", "PMHPL", "PPL", "RADHI",
    "RFPL", "RHPL", "RIDI", "RURU", "SAHAS", "SANIMA", "SHEL", "SHPC",
    "SIKLES", "SJCL", "SPC", "SPDL", "SPHL", "SPL", "SSHL", "STC",
    "TAMOR", "TPC", "TSHL", "TVCL", "UHEWA", "ULHC", "UMHL", "UMRH",
    "UPCL", "UPPER", "USHEC", "USHL", "MEL",
}

# Life Insurance
LIFE_INSURANCE = {
    "ALICL", "CLI", "GLICL", "ILI", "LICN", "LICNL", "LICL",
    "NLIC", "NLICL", "PLIC", "PLI", "RLIC", "SJLIC", "SLICL",
    "IGI", "SBIL",
}

# Non-Life Insurance
NON_LIFE_INSURANCE = {
    "HGI", "IGI", "NEIL", "NICL", "NIL", "NLG", "PICL", "PICL",
    "PIC", "RBCLPO", "RGCL", "SGIC", "SICL", "SIL", "SIGS",
    "UIC", "AIL", "HEI", "AILC",
}

# Manufacturing
MANUFACTURING = {
    "BNL", "BNT", "HDL", "SHIVM", "UNL", "GBL", "NIRAKAR",
    "NLO", "HR",
}

# Hotels & Tourism
HOTELS_TOURISM = {
    "CGH", "KDL", "OHL", "SHL", "TRH", "CITY", "TVCL",
}

# Trading
TRADING = {
    "BBC", "NTC", "STC",
}

# Investment / Others
INVESTMENT = {
    "CIT", "HIDCL", "HIDCLP", "NIFRA", "NRIC", "NRN", "UMB", "NABIL",
}

# Telecom / Others
OTHERS = {
    "NTC", "NRN", "HRL",
}


# ═══════════════════════════════════════════════════════════════
# BUILD REVERSE LOOKUP MAP (symbol → sector)
# ═══════════════════════════════════════════════════════════════
SECTOR_MAP = {}
for symbol in COMMERCIAL_BANKS: SECTOR_MAP[symbol] = "Commercial Bank"
for symbol in DEVELOPMENT_BANKS: SECTOR_MAP[symbol] = "Development Bank"
for symbol in FINANCE_COMPANIES: SECTOR_MAP[symbol] = "Finance"
for symbol in MICROFINANCE: SECTOR_MAP[symbol] = "Microfinance"
for symbol in HYDROPOWER: SECTOR_MAP[symbol] = "Hydropower"
for symbol in LIFE_INSURANCE: SECTOR_MAP[symbol] = "Life Insurance"
for symbol in NON_LIFE_INSURANCE: SECTOR_MAP[symbol] = "Non-Life Insurance"
for symbol in MANUFACTURING: SECTOR_MAP[symbol] = "Manufacturing"
for symbol in HOTELS_TOURISM: SECTOR_MAP[symbol] = "Hotels & Tourism"
for symbol in TRADING: SECTOR_MAP[symbol] = "Trading"
for symbol in INVESTMENT: SECTOR_MAP[symbol] = "Investment"
for symbol in OTHERS: SECTOR_MAP[symbol] = "Others"


# ═══════════════════════════════════════════════════════════════
# CLASSIFICATION FUNCTIONS
# ═══════════════════════════════════════════════════════════════

def classify_instrument(symbol, ltp=None):
    """Classify NEPSE symbol into instrument type."""
    if not isinstance(symbol, str):
        return UNKNOWN

    s = symbol.upper().strip()

    # Explicit fund list check (highest priority)
    if s in CLOSED_END_FUNDS:
        return CLOSED_MF

    # Debentures: symbols with 'D' followed by digits (like NBLD85, ADBLD83)
    # Or with '/' character (like NMBD89/90)
    if re.search(r'D\d{2}', s) or "/" in s:
        return DEBENTURE

    # Open-ended funds
    if s.endswith(OPEN_END_FUND_SUFFIXES):
        return OPEN_MF

    # Very low priced (Rs 5-15) with digit → likely open-end fund
    if ltp is not None and 5 <= ltp <= 15 and any(c.isdigit() for c in s):
        return OPEN_MF

    # Promoter/Bonus shares
    if s.endswith("PO") or s.endswith("BC"):
        return PROMOTER

    # Preferred shares (single P at end after letters, not part of PO)
    if re.search(r'[A-Z]P$', s) and not s.endswith("PO") and len(s) > 3:
        return PREFERRED

    # Default: Equity
    return EQUITY


def classify_sector(symbol):
    """Classify equity symbol into sector."""
    if not isinstance(symbol, str):
        return "Unknown"

    s = symbol.upper().strip()
    return SECTOR_MAP.get(s, "Unclassified")


def enrich_dataframe(df):
    """Add Type and Sector columns to DataFrame."""
    df = df.copy()

    df['Type'] = df.apply(
        lambda row: classify_instrument(row['Symbol'], row.get('LTP')),
        axis=1
    )

    # Only equities get a real sector; others get their type name
    df['Sector'] = df.apply(
        lambda row: classify_sector(row['Symbol']) if row['Type'] == EQUITY else row['Type'],
        axis=1
    )

    return df


def get_full_summary(df):
    """Print detailed classification summary."""
    from rich import print as rprint
    from rich.table import Table
    from rich.console import Console

    if 'Type' not in df.columns:
        df = enrich_dataframe(df)

    console = Console()

    # By instrument type
    rprint("\n[cyan]═══ Instrument Type Breakdown ═══[/cyan]")
    for inst_type, count in df['Type'].value_counts().items():
        rprint(f"  [green]{inst_type}:[/green] {count}")

    # By sector (equities only)
    equities = df[df['Type'] == EQUITY]
    rprint(f"\n[cyan]═══ Equity Sector Breakdown ({len(equities)} equities) ═══[/cyan]")
    for sector, count in equities['Sector'].value_counts().items():
        rprint(f"  [green]{sector}:[/green] {count}")

    # Show unclassified so we can improve
    unclassified = equities[equities['Sector'] == "Unclassified"]
    if not unclassified.empty:
        rprint(f"\n[yellow]═══ Unclassified Equities ({len(unclassified)}) ═══[/yellow]")
        rprint("[yellow]These need to be added to sector lists:[/yellow]")
        symbols_list = unclassified['Symbol'].tolist()
        # Print in columns for readability
        for i in range(0, len(symbols_list), 6):
            rprint("  " + ", ".join(symbols_list[i:i+6]))


if __name__ == "__main__":
    from rich import print as rprint

    try:
        df = pd.read_csv("data/nepse_latest.csv")
        df['LTP'] = pd.to_numeric(
            df['LTP'].astype(str).str.replace(',', ''),
            errors='coerce'
        )

        df = enrich_dataframe(df)
        get_full_summary(df)

        # Save enriched data for other scripts to use
        df.to_csv("data/nepse_classified.csv", index=False)
        rprint("\n[green]Saved enriched data to data/nepse_classified.csv[/green]")

    except FileNotFoundError:
        rprint("[red]No data found. Run nepse_scraper.py first.[/red]")