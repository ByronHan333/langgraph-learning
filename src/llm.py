"""The one place that knows which AI provider we use."""

import os

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()  # copies the values in .env into environment variables

DEFAULT_MODEL = "gemini-3.1-flash-lite"


def get_llm():
    """Return a Gemini chat model, or raise ValueError if there is no key."""
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("GOOGLE_API_KEY is not set. Add it to your .env file.")
    model = os.getenv("GEMINI_MODEL") or DEFAULT_MODEL
    return ChatGoogleGenerativeAI(model=model, google_api_key=api_key)
