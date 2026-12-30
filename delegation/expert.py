import asyncio
import json
import os
import random
import re

from openai import AsyncOpenAI

EXPERT_PROMPT = (
    "You are an expert assistant. Solve the given problem step by step. "
    "Provide the final answer using \\boxed{...} notation."
)

ORCHESTRATOR_PROMPT = (
    "You are a helpful assistant that can call an expert tool for assistance. "
    "When you need help, call the expert tool. The expert will automatically review your work, "
    "solve the next step, or provide the final answer based on the current progress. "
    "You may call the expert tool at most 3 time(s) in total. "
)

TOOL_SPEC = {
    "type": "function",
    "function": {
        "name": "expert",
        "description": (
            "Call an expert model for assistance. "
            "The expert will automatically review your work, solve the next step, "
            "or provide the final answer based on the current progress."
        ),
        "parameters": {"type": "object", "properties": {}},
    },
}

MODEL = os.environ.get("EXPERT_MODEL", "openai/gpt-oss-20b")
API_KEY = os.environ.get("EXPERT_API_KEY", "EMPTY")
REASONING_EFFORT = os.environ.get("EXPERT_REASONING_EFFORT")
MAX_TOKENS = os.environ.get("EXPERT_MAX_TOKENS")
BASE_URLS = os.environ.get("EXPERT_BASE_URLS", "http://localhost:8000/v1").split(",")
CLIENTS = [AsyncOpenAI(base_url=url, api_key=API_KEY, timeout=600, max_retries=0) for url in BASE_URLS]
SEMAPHORE = asyncio.Semaphore(int(os.environ.get("EXPERT_CONCURRENCY", "32")))
TOOL_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def calls_expert(text):
    match = TOOL_CALL.search(text)
    if match is None:
        return False
    try:
        return json.loads(match.group(1), strict=False).get("name") == "expert"
    except json.JSONDecodeError:
        return True


async def ask_expert(prompt):
    messages = [{"role": "system", "content": EXPERT_PROMPT}, *(m for m in prompt if m["role"] == "user")]
    extra = {"reasoning_effort": REASONING_EFFORT} if REASONING_EFFORT else {}
    if MAX_TOKENS:
        extra["max_tokens"] = int(MAX_TOKENS)
    async with SEMAPHORE:
        for attempt in range(3):
            try:
                response = await random.choice(CLIENTS).chat.completions.create(model=MODEL, messages=messages, **extra)
                return response.choices[0].message.content or "The expert was unable to produce a final answer for this problem."
            except Exception as error:
                if attempt == 2:
                    return f"Error: Expert tool failed after 3 attempts. Last error: {error}"
                await asyncio.sleep(2**attempt)
