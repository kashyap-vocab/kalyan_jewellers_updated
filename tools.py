# tools.py
from langchain.tools import tool
from pydantic import BaseModel, Field
from typing import Optional
import os
import json

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")

with open(os.path.join(DATA_DIR, "gold.json"), "r") as f:
    GOLD_PRICES = json.load(f)

with open(os.path.join(DATA_DIR, "silver.json"), "r") as f:
    SILVER_PRICES = json.load(f)

with open(os.path.join(DATA_DIR, "platinum.json"), "r") as f:
    PLATINUM_PRICES = json.load(f)

with open(os.path.join(DATA_DIR, "shop_timings.json"), "r") as f:
    SHOP_TIMINGS = json.load(f)

# -------- Gold Tool --------
def gold_price_tool(weight: float = 1.0, purity: str = "24k"):
    """
    Returns gold price based on purity and weight (grams)
    JSON keys: 22k, 24k, 18k
    """
    print("[GOLD TOOL] start")
    rate = GOLD_PRICES.get(purity, GOLD_PRICES["24k"])
    total = rate * float(weight)
    return f"The price of {float(weight)}g {purity} gold is ₹{total}."
    
# -------- Silver Tool --------
DEFAULT_SILVER_STATE = "Karnataka"

def silver_price_tool(weight: float = 1.0, state: str | None = None):
    """
    Returns silver price based on state and weight (grams)
    Defaults to Karnataka if state not found
    """
    print("[SILVER TOOL] start")
    selected_state = state if state in SILVER_PRICES else DEFAULT_SILVER_STATE
    rate = SILVER_PRICES[selected_state]
    total = rate * float(weight)
    return f"The price of {float(weight)}g silver in {selected_state} is ₹{total}."

# -------- Platinum Tool --------
def platinum_price_tool(weight: float = 1.0):
    """
    Returns platinum price based on weight (grams)
    Price is uniform across India
    """
    print("[PLATINUM TOOL] start")
    rate = PLATINUM_PRICES["cost"]
    total = rate * float(weight)
    return f"The price of {float(weight)}g platinum is ₹{total}."

# ----------- Shop timings ---------------------------------------
DEFAULT_STATE = "Karnataka"
DEFAULT_CITY = "Belgaum"

def shop_timings_tool(state: str | None = None, city: str | None = None):
    """
    Returns shop timings for the given state and city.
    If state or city not found, defaults to Karnataka -> Belgaum.
    """
    print("[SHOP TIMINGS TOOL] start")
    selected_state = state if state in SHOP_TIMINGS else DEFAULT_STATE
    state_cities = SHOP_TIMINGS.get(selected_state, {})
    # If city not provided or invalid for this state, pick a deterministic valid default for that state
    if city in state_cities:
        selected_city = city
    else:
        # choose DEFAULT_CITY if it exists in this state, otherwise first city alphabetically
        if DEFAULT_CITY in state_cities:
            selected_city = DEFAULT_CITY
        else:
            selected_city = sorted(state_cities.keys())[0] if state_cities else DEFAULT_CITY
    timing = SHOP_TIMINGS[selected_state][selected_city]
    return f"The shop timing for {selected_city} in {selected_state} is {timing}."




