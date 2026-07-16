# 🇳🇵 NEPSE AI Agent

An AI-powered stock analysis agent for the Nepal Stock Exchange (NEPSE).

## What It Does

- Scrapes all 362 NEPSE stocks live from merolagani.com
- Computes technical indicators (RSI, MACD, SMA, Bollinger Bands)
- Ranks top opportunities using a multi-factor scoring system
- Uses AI to generate professional market analysis and trading insights
- Builds daily price history automatically for long-term analysis

## Tech Stack

Python 3.11, pandas, BeautifulSoup4, ta (technical analysis), OpenRouter API (free tier), rich

## How To Run

```bash
# Install dependencies
pip install -r requirements.txt

# Add your free OpenRouter API key
echo "OPENROUTER_API_KEY=your_key_here" > .env

# Fetch today's NEPSE data
python src/nepse_scraper.py

# Get AI market analysis
python src/nepse_analyzer.py

# Scan for best opportunities
python src/opportunity_scanner.py

# Collect daily snapshot for history building
python src/daily_collector.py
```

Get a free API key at https://openrouter.ai

## Architecture