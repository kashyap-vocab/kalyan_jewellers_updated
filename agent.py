import os
from langgraph.graph import StateGraph, MessagesState, START, END
from tools import gold_price_tool, silver_price_tool, platinum_price_tool, shop_timings_tool, SHOP_TIMINGS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, AIMessage
from pydantic import BaseModel, Field, ValidationError
from typing import Optional, Literal
import json
import re
from system_message import shop_system_message,metal_gold,metal_silver,metal_platinum

llm = ChatGoogleGenerativeAI(
    model='gemini-2.0-flash',
    api_key="AIzaSyBigOJy0cagM5JsXnN0EH7AR2BjAUJD2AE",  # os.getenv("GOOGLE_API_KEY"),
    temperature=0.85,
    top_p=1,
    max_output_tokens=70
)

# -------------------------------
# Strict JSON helpers to reduce hallucinations
# -------------------------------

class GoldParams(BaseModel):
    weight: float = Field(default=1, ge=0.01, le=10000)
    purity: Literal['18k', '22k', '24k'] = '24k'

class SilverParams(BaseModel):
    weight: float = Field(default=1, ge=0.01, le=10000)
    state: Optional[str] = None

class PlatinumParams(BaseModel):
    weight: float = Field(default=1, ge=0.01, le=10000)

class ShopParams(BaseModel):
    state: Optional[str] = None
    city: Optional[str] = None


def _extract_json(content: str) -> Optional[dict]:
    match = re.search(r"\{[\s\S]*\}", content)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except Exception:
        return None


def _invoke_llm_for_schema(prompt: str, model_cls: type[BaseModel], fallback: BaseModel) -> BaseModel:
    """Call LLM once with strict JSON instructions and validate via Pydantic."""
    strict_prompt = (
        prompt
        + "\n\nIMPORTANT: Return ONLY a single JSON object matching the schema, no extra text."
    )
    try:
        content = llm.invoke(strict_prompt).content
    except Exception:
        return fallback
    data = _extract_json(content) or {}
    try:
        return model_cls(**data)
    except ValidationError:
        return fallback

# -------------------------------
# Tool nodes that use Gemini for intelligent parsing
# -------------------------------

import random

def pick_opener(session_store: dict, session_id: str, openers: list, memory_key: str):
    last_opener = session_store.get(session_id, {}).get(memory_key)
    choices = [o for o in openers if o != last_opener]
    if not choices:
        choices = openers.copy()
    opener = random.choice(choices)
    session_store.setdefault(session_id, {})[memory_key] = opener
    return opener


def gold_tool_node(state):
    print("[DEBUG] Gold Tool Node Invoked")
    messages = state.get("messages", [])
    if messages:
        last_message = messages[-1].content or ""

        extract_prompt = f"""
        Extract gold weight (in grams), purity, and optional location (state or city) from this message.
        The message can be in Hindi, English, or mixed language with spelling mistakes.

        User message: "{last_message}"

        Return ONLY a JSON in this exact format:
        {{"weight": number, "purity": "18k"|"22k"|"24k", "location": "string"}}

        Defaults:
        - weight = 1
        - purity = "24k"
        - location = "" if not found
        """

        try:
            # Use strict schema validation
            raw_response = llm.invoke(extract_prompt).content
            json_match = _extract_json(raw_response) or {}
            weight = float(json_match.get("weight", 1))
            purity = json_match.get("purity", "24k")
            location = json_match.get("location", "").strip()
        except Exception:
            weight = 1
            purity = "24k"
            location = ""

        result = gold_price_tool(weight=weight, purity=purity)

        GOLD_OPENERS = [
        "Gold is trading at",
        "The gold rate stands at",
        "Here’s the latest gold price:",
        "Right now, gold costs",
        "Current gold value is",
        "Today’s gold rate:",
        "Latest gold price update:"
    ]
        opener = random.choice(GOLD_OPENERS)  # simple random choice

        rewrite_prompt = f"""
        You MUST start your reply with this EXACT opener: "{opener}"

        {metal_gold}

        The user asked: "{last_message}"
        Extracted details → Weight: {weight} grams, Purity: {purity}, Location: "{location if location else 'Not specified'}"
        Tool returned: {result}

        Write a **natural and friendly** single-sentence response that includes:
        - Today's gold price
        - Mention the location if provided (else just say 'today')
        - Mention purity and weight if more than 1 gram
        - Keep tone warm and professional (no emojis)

        Return ONLY the final sentence.
        """

        print("[DEBUG] GOLD_REWRITE_PROMPT SENT TO LLM")
        friendly_result = llm.invoke(rewrite_prompt).content.strip()
        return {"messages": [AIMessage(content=friendly_result)]}

    return {"messages": [AIMessage(content="I couldn't process your request for gold price.")]}

def silver_tool_node(state):
    print("[DEBUG] Silver Tool Node Invoked")
    messages = state.get("messages", [])
    if messages:
        last_message = messages[-1].content or ""
        
        # Extract weight and state
        prompt = f"""
                Extract the weight (in grams) and state from this user message.
                The message can be in Hindi, English, or mixed language with spelling mistakes.

                User message: "{last_message}"

                Available states: Kerala, Tamil Nadu, Karnataka, Andhra Pradesh, Telangana, North

                Special Rules:
                - If the state mentioned is NOT in the available list but belongs to North India (like Delhi, Punjab, Haryana, UP, Bihar, Rajasthan, etc.), then use "North".
                - If weight not found, use 1.
                - If state not found ask the user to specify a valid state from the available list.

                Return ONLY a JSON in this exact format:
                {{"weight": number, "state": "string"}}
                """

        params = _invoke_llm_for_schema(
            prompt=prompt,
            model_cls=SilverParams,
            fallback=SilverParams()
        )
        weight = params.weight
        state_name = params.state
        
        result = silver_price_tool(weight=weight, state=state_name)
        SILVER_OPENERS = [
            "The silver rate stands at",
            "Here’s the latest silver price:",
            "Right now, silver costs",
            "Current silver value is",
            "Silver is priced at",
            "As of today, the silver rate is",
            "Silver currently goes for",
            "Today’s silver rate:",
            "Latest silver price update:"
        ]
        opener = random.choice(SILVER_OPENERS)


        rewrite_prompt = f"""
        You MUST start your reply with this EXACT opener: "{opener}"

        {metal_silver}

        The user asked: "{last_message}"
        Extracted details → State: {state_name}, Weight: {weight} grams
        Tool returned: {result}

        Now rewrite it into a friendly, natural sentence that **mentions the state** and **weight if more than 1 gram**.

        Examples:
        - "Today's silver price in Andhra Pradesh is ₹116 per gram."
        - "The current silver price in Karnataka for 10 grams is ₹1,160."

        Return ONLY the final sentence.
        """

        friendly_result = llm.invoke(rewrite_prompt).content.strip()
        return {"messages": [AIMessage(content=friendly_result)]}

    return {"messages": [AIMessage(content="I couldn't process your request for silver price.")]}

def platinum_tool_node(state):
    """Returns the current platinum price in a friendly format."""
    print("[DEBUG] Platinum Tool Node Invoked")
    messages = state.get("messages", [])
    if messages:
        last_message = messages[-1].content or ""

        extract_prompt = f"""
        Extract platinum weight (in grams) and optional location (state or city) from this message.
        The message can be in Hindi, English, or mixed language with spelling mistakes.

        User message: "{last_message}"

        Return ONLY a JSON in this exact format:
        {{"weight": number, "location": "string"}}

        Defaults:
        - weight = 1
        - location = "" if not found
        """

        try:
            raw_response = llm.invoke(extract_prompt).content
            json_match = _extract_json(raw_response) or {}
            weight = float(json_match.get("weight", 1))
            location = json_match.get("location", "").strip()
        except Exception:
            weight = 1
            location = ""

        result = platinum_price_tool(weight=weight)
        PLATINUM_OPENERS = [
            "The platinum rate stands at",
            "Here’s the latest platinum price:",
            "Right now, platinum costs",
            "Current platinum value is",
            "Platinum is priced at",
            "As of today, the platinum rate is",
            "Today’s platinum rate:",
            "Latest platinum price update:"
        ]
        opener = random.choice(PLATINUM_OPENERS)

 
        rewrite_prompt = f"""
        You MUST start your reply with this EXACT opener: "{opener}"

        {metal_platinum}

        The user asked: "{last_message}"
        Extracted details → Weight: {weight} grams, Location: "{location if location else 'Not specified'}"
        Tool returned: {result}

        Write a single-sentence response that:
        - Mentions today's platinum price
        - Includes the location if available (e.g., "in Bangalore")
        - Includes weight if more than 1 gram
        - Tone: warm, professional, natural (no emojis)

        Return ONLY the final sentence.
        """

        friendly_result = llm.invoke(rewrite_prompt).content.strip()
        return {"messages": [AIMessage(content=friendly_result)]}

    return {"messages": [AIMessage(content="I couldn't process your request for platinum price.")]}

def shop_tool_node(state):
    """Returns the shop timings for the user query using Gemini for parsing."""
    print("[DEBUG] Shop Tool Node Invoked")
    messages = state.get("messages", [])
    if messages:
        last_message = messages[-1].content or ""
        
        # Use Gemini to extract state and city from any language/text
        prompt = f"""
                Extract the state and city from this user message.
                The message can be in Hindi, English, or mixed language with spelling mistakes.
                
                User message: "{last_message}"
                
                
                Return ONLY a JSON in this exact format:
                {{"state": "string", "city": "string"}}
                

                IMPORTANT:
                - If the user asks for a specific city, try to match it to available cities.
                - If there are spelling mistakes, try to match the nearest possible city name.
                - If state or city cannot be confidently identified, politely ask the user to confirm or check the name.
                """
        
        params = _invoke_llm_for_schema(
            prompt=prompt,
            model_cls=ShopParams,
            fallback=ShopParams()
        )
        state = params.state
        city = params.city

       
        # Validate extracted names against known data. If invalid, ask for confirmation with suggestions.
        known_states = set(SHOP_TIMINGS.keys())
        if state not in known_states:
            suggestions = ", ".join(sorted(list(known_states))[:6])
            return {"messages": [AIMessage(content=(
                f"I couldn't find the state '{state}'. Please confirm the spelling. "
                f"Some examples: {suggestions}."
            ))]}

        state_cities = SHOP_TIMINGS.get(state, {})
        if city not in state_cities:
            example_cities = ", ".join(sorted(list(state_cities.keys()))[:8])
            return {"messages": [AIMessage(content=(
                f"I couldn't find the city '{city}' in {state}. Please check the spelling or specify a nearby area. "
                f"Cities I can answer for in {state} include: {example_cities}."
            ))]}
        
        result = shop_timings_tool(state=state, city=city)

        # Friendly rewrite for shop timings using the dedicated system message (varied greeting)
        prompt = f"""
            {shop_system_message}

            The shop_timings_tool returned: {result}

            """
        friendly = llm.invoke(prompt).content.strip()
        return {"messages": [AIMessage(content=friendly)]}
    return {"messages": [AIMessage(content="I couldn't process your request for shop timings.")]}


# -------------------------------
# Friendly redirect node
# -------------------------------
def friendly_redirect_node(state):
    """Creates a friendly, creative nudge guiding users to ask about prices or shop timings."""
    print("[DEBUG] Friendly Redirect Node Invoked")
    messages = state.get("messages", [])
    user_text = messages[-1].content if messages else ""

    prompt = f"""
        The user asked: "{user_text}"

        Your job:
        - Write a short, friendly, and *human-like* response that feels natural, engaging, and slightly witty.
        - The tone should be professional but conversational, with a touch of humor or personality—avoid sounding robotic or repetitive.
        - Every response must feel fresh and unique (use different phrasing, sentence structure, and style each time).
        - Subtle humor or creativity is welcome, but keep it classy and relevant (no forced jokes).
        - Do NOT include emojis or slang, but a natural, warm vibe is essential.
        - Mention that I can assist with gold, silver, and platinum prices in India, and shop timings for any state and city.
        - Give 1–2 practical example questions that feel natural and varied in tone (e.g., “What’s today’s gold rate in Chennai?” or “Is the Cochin showroom open on Sunday?”).
        - Keep it short and punchy: 1–2 sentences, max 35 words.
        - Avoid repeating the same style—introduce small twists like rhetorical questions, playful curiosity, or casual phrasing.
        - Do NOT include quotes or meta-instructions in the final answer.

        Return ONLY the response text.
    """



    try:
        _resp = llm.invoke(prompt)
        _text = getattr(_resp, "content", "") or (str(_resp) if _resp is not None else "")
        reply = _text.strip()
        if not reply:
            raise ValueError("Empty LLM reply")
    except Exception:
        reply = (
            "I can help withv prices or shop timings. "
            "Please ask about those topics."
        )

    return {"messages": [AIMessage(content=reply)]}

def main_router_node(state):
    """Single-hop router that tolerates order/grammar issues in user text."""
    print("[DEBUG] Main Router Node Invoked")
    messages = state.get("messages", [])
    if not messages:
        return {"next": "END"}
    
    last_message = messages[-1].content
    
    prompt = f"""
            You are the main router. Decide which node to route to.
            Return exactly one of: 'GoldTool', 'SilverTool', 'PlatinumTool', 'ShopTool', or 'END'.

            The message can be in Hindi, English, or mixed language with spelling mistakes and unusual word order.
            
            Signals for metals (prefer a metal tool over END when in doubt):
            - gold, gld, golld, सोना, price, rate, 18k, 22k, 24k, grams, g, kg
            - silver, silvr, slvr, चांदी, state mentions (Karnataka, Tamil Nadu, etc.)
            - platinum, platnum, प्लैटिनम

            Signals for shop timings:
            - shop, store, timing, hours, दुकान, समय, शहर/City + state

            User message: "{last_message}"
            
            Return only the node name, nothing else.
            """
    
    try:
        choice = llm.invoke(prompt).content.strip().replace('"', '').replace("'", "")
    except Exception:
        choice = 'END'
    
    valid_choices = ['GoldTool', 'SilverTool', 'PlatinumTool', 'ShopTool', 'END']
    if choice not in valid_choices:
        choice = 'END'
    
    return {"next": choice}

def intent_classifier_node(state):
    print("[DEBUG] Intent Classifier Node Invoked")
    
    # Extract messages from state
    messages = state.get("messages", [])
    if not messages:
        print("[DEBUG] No messages found in state. Defaulting to Fallback.")
        return {"intent": "Fallback"}
    
    # Get last user message
    last_message = messages[-1].content.strip()
    print(f"[DEBUG] Last user message: {last_message}")
    
    # Prompt for LLM-based classification
    prompt = f"""
    You are an intent classification assistant for a chatbot.
    Classify the user's intent into exactly ONE of these categories:
    - MetalPricing
    - ShopInfo
    - Fallback

    User message: "{last_message}"

    Rules:
    - If the user asks about the price or rate of gold, silver, or platinum → MetalPricing
    - If the user asks about shop opening or closing times, hours, or schedule → ShopInfo
    - If the message is unrelated or ambiguous → Fallback

    Respond with ONLY ONE of these words: MetalPricing, ShopInfo, or Fallback.
    """

    try:
        # Call LLM for intent prediction
        response = llm.invoke(prompt)
        intent = response.content.strip()
        print(f"[DEBUG] Raw LLM Intent: {intent}")
    except Exception as e:
        print(f"[ERROR] LLM call failed: {e}")
        intent = "Fallback"
    
    # Validate intent output
    valid_intents = ["MetalPricing", "ShopInfo", "Fallback"]
    if intent not in valid_intents:
        print(f"[DEBUG] Invalid intent '{intent}', forcing Fallback.")
        intent = "Fallback"

    print(f"[DEBUG] Final Classified Intent: {intent}")
    return {"intent": intent}

def metal_pricing_router_node(state):
    messages = state.get("messages", [])
    last_message = messages[-1].content if messages else ""

    prompt = f"""
    The user asked: "{last_message}"
    Decide which metal they are asking about.
    Options: GoldTool, SilverTool, PlatinumTool.

    Return only one: GoldTool, SilverTool, PlatinumTool.
    """

    try:
        choice = llm.invoke(prompt).content.strip()
    except Exception:
        choice = "GoldTool"

    if choice not in ["GoldTool", "SilverTool", "PlatinumTool"]:
        choice = "GoldTool"

    return {"next": choice}


builder = StateGraph(MessagesState)

# Add nodes
builder.add_node("MainRouter", main_router_node)
builder.add_node("GoldTool", gold_tool_node)
builder.add_node("SilverTool", silver_tool_node)
builder.add_node("PlatinumTool", platinum_tool_node)
builder.add_node("ShopTool", shop_tool_node)
builder.add_node("FriendlyRedirect", friendly_redirect_node)
builder.add_node("IntentClassifier", intent_classifier_node)
builder.add_node("MetalPricingRouter", metal_pricing_router_node)

# Add edges
builder.add_edge(START, "IntentClassifier")

builder.add_conditional_edges(
    "IntentClassifier",
    lambda s: s.get("intent", "Fallback"),
    {
        "MetalPricing": "MetalPricingRouter",
        "ShopInfo": "ShopTool",
        "Fallback": "FriendlyRedirect"
    }
)

builder.add_conditional_edges(
    "MetalPricingRouter",
    lambda s: s.get("next", "GoldTool"),
    {
        "GoldTool": "GoldTool",
        "SilverTool": "SilverTool",
        "PlatinumTool": "PlatinumTool"
    }
)

# Tool completion edges
builder.add_edge("GoldTool", "MainRouter")
builder.add_edge("SilverTool", "MainRouter")
builder.add_edge("PlatinumTool", "MainRouter")
builder.add_edge("ShopTool", "MainRouter")
builder.add_edge("FriendlyRedirect", "MainRouter")

# Compile the graph
graph = builder.compile()
print("[DEBUG] StateGraph compiled successfully!")

