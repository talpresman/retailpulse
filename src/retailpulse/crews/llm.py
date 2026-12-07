"""The one LLM every agent uses: a small, cheap OpenAI model (MODEL in .env)."""
import os

from crewai import LLM


def make_llm() -> LLM:
    return LLM(model=os.getenv("MODEL", "gpt-4o-mini"), temperature=0)
