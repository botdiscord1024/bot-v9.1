import asyncio
import time
import os
from datetime import date

import google.generativeai as genai

_api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")

if _api_key:
    genai.configure(api_key=_api_key)
    print(f"✅ Gemini API key loaded (starts with: {_api_key[:8]}...)")
else:
    print("❌ CRITICAL: No Gemini API key found! Set GEMINI_API_KEY in environment variables.")

MAX_CALLS_PER_DAY = 200
MAX_CALLS_PER_30S = 10

# ── Internal State ─────────────────────────────────────────────────────────
_calls_today     = 0
_today_date      = date.today()
_request_history = []
_lock            = asyncio.Lock()


def _reset_daily_if_needed():
    global _calls_today, _today_date
    today = date.today()
    if today != _today_date:
        _calls_today = 0
        _today_date  = today


async def ask_gemini(
    contents,
    system=None,
    model_name="gemini-1.5-flash",
    history=None,
    safety_settings=None,
):
    global _calls_today, _request_history

    if not _api_key:
        return "❌ No Gemini API key configured. Please set GEMINI_API_KEY in Render environment variables."

    async with _lock:
        _reset_daily_if_needed()

        if _calls_today >= MAX_CALLS_PER_DAY:
            print("❌ Gemini Guard: Daily limit reached!")
            return "⚠️ The daily limit for AI requests has been reached. Please try again tomorrow."

        now = time.time()
        _request_history = [t for t in _request_history if now - t < 30]
        if len(_request_history) >= MAX_CALLS_PER_30S:
            print(f"⚠️ Gemini Guard: Rate-limiting ({len(_request_history)} in 30s)")
            return "⏱️ The system is currently busy. Please try again in a few seconds!"

        _request_history.append(now)
        _calls_today += 1

    try:
        kwargs = {"model_name": model_name}
        if system:
            kwargs["system_instruction"] = system

        model = genai.GenerativeModel(**kwargs)

        if history:
            # Multi-turn with reply-chain history
            chat     = await asyncio.to_thread(model.start_chat, history=history)
            response = await asyncio.to_thread(chat.send_message, contents)
        else:
            response = await asyncio.to_thread(model.generate_content, contents)

        return response.text.strip()

    except Exception as e:
        print(f"❌ Gemini Guard Core Error ({type(e).__name__}): {e}")
        raise e


def get_stats() -> dict:
    _reset_daily_if_needed()
    now = time.time()
    active_30s = len([t for t in _request_history if now - t < 30])
    return {
        "calls_today":    _calls_today,
        "calls_this_30s": active_30s,
        "daily_limit":    MAX_CALLS_PER_DAY,
    }
