"""The one place that knows about AI providers: Qwen and Gemini."""

import os

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI

# Copy the values in .env into environment variables. override=True makes .env
# win over old copies that a terminal may still be holding.
load_dotenv(override=True)

PROVIDERS = ["gemini", "qwen"]
TIMEOUT = 30  # seconds to wait before giving up on an attempt

# Qwen accepts OpenAI-style requests, so we use the OpenAI client with
# Alibaba Cloud's address. This address needs a key from the Beijing region.
QWEN_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"


def get_key(name):
    key = os.getenv(name)
    if not key:
        raise ValueError(f"{name} is not set. Add it to your .env file.")
    return key


def default_provider():
    """The provider named by LLM_PROVIDER in .env, or gemini."""
    return (os.getenv("LLM_PROVIDER") or "gemini").strip().lower()


def get_llm(provider=None):
    """Return a chat model. Raises ValueError if the setup is incomplete."""
    provider = provider or default_provider()

    if provider == "qwen":
        return ChatOpenAI(
            model=os.getenv("QWEN_MODEL") or "qwen3.8-flash",
            api_key=get_key("DASHSCOPE_API_KEY"),
            base_url=QWEN_URL,
            timeout=TIMEOUT,
            max_retries=1,  # 1 retry, so 2 attempts in total
            extra_body={"enable_thinking": False},  # answer directly: faster
        )
    if provider == "gemini":
        return ChatGoogleGenerativeAI(
            model=os.getenv("GEMINI_MODEL") or "gemini-3.1-flash-lite",
            google_api_key=get_key("GOOGLE_API_KEY"),
            timeout=TIMEOUT,
            max_retries=2,  # this library counts attempts: 2 in total
        )
    raise ValueError(f"Unknown provider '{provider}'. Use one of: {PROVIDERS}")
