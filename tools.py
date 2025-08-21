from __future__ import annotations
import requests
from langchain.tools import Tool


def _weather(city: str) -> str:
    try:
        r = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={"latitude": 0, "longitude": 0, "hourly": "temperature_2m"},
            timeout=15,
        )
        if r.ok:
            return f"Weather demo: fetched hourly temps for {city} (sample)."
        return f"Weather API error: status {r.status_code}"
    except Exception as e:
        return f"Weather tool failed: {e}"


def _stock_price(ticker: str) -> str:
    try:
        import time

        now = int(time.time())
        start = now - 86400
        url = (
            f"https://query1.finance.yahoo.com/v7/finance/download/{ticker.upper()}?"
            f"period1={start}&period2={now}&interval=1d&events=history"
        )
        r = requests.get(url, timeout=15)
        if r.ok and "Close" in r.text:
            last = r.text.strip().splitlines()[-1].split(",")
            return f"Approx latest close for {ticker.upper()}: {last[4]} (demo)"
        return f"Stock API error for {ticker.upper()}: status {r.status_code}"
    except Exception as e:
        return f"Stock tool failed: {e}"


weather_tool = Tool(
    name="weather",
    func=_weather,
    description="Get simple weather info for a city, e.g., 'Lahore' or 'Karachi'",
)

stock_tool = Tool(
    name="stock_price",
    func=_stock_price,
    description="Get demo stock price by ticker, e.g., 'AAPL' or 'GOOG'",
)

TOOLS = [weather_tool, stock_tool]
