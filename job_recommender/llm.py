"""Tiny provider-agnostic LLM wrapper.

Set ONE environment variable before running the app:
  Windows PowerShell:  $env:GEMINI_API_KEY="your_key"        (free key: aistudio.google.com)
                       $env:ANTHROPIC_API_KEY="your_key"     (paid)
Optional: GEMINI_MODEL (default gemini-3.5-flash) / LLM_MODEL (Claude model name).
Without a key the system still works - the Orchestrator falls back to its rule-based mode.
"""
import json
import os
import re


class LLM:
    def __init__(self):
        if os.getenv("GEMINI_API_KEY"):
            self.provider = "gemini"
        elif os.getenv("ANTHROPIC_API_KEY"):
            self.provider = "anthropic"
        else:
            self.provider = None

    @property
    def available(self) -> bool:
        return self.provider is not None

    def complete(self, prompt: str, max_tokens: int = 700) -> str:
        if self.provider == "gemini":
            from google import genai
            client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
            resp = client.models.generate_content(
                model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash"), contents=prompt
            )
            return resp.text or ""
        if self.provider == "anthropic":
            import anthropic
            msg = anthropic.Anthropic().messages.create(
                model=os.getenv("LLM_MODEL", "claude-sonnet-5-5"),
                max_tokens=max_tokens,
                messages=[{"role": "user", "content": prompt}],
            )
            return msg.content[0].text
        raise RuntimeError("No LLM API key configured")


def parse_json_object(text: str) -> dict:
    """Extract the first JSON object from an LLM reply (handles ```json fences and extra text)."""
    text = re.sub(r"```(?:json)?", "", text or "")
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object in LLM reply")
    return json.loads(text[start:end + 1])
