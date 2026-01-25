"""Shared LLM and tool initialization utilities."""

import os

from dotenv import load_dotenv
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch


def _ensure_env_loaded():
    """Ensure environment variables are loaded from .env if not already loaded."""
    if not os.getenv("HUGGINGFACEHUB_API_TOKEN"):
        load_dotenv()


def get_llm_endpoint():
    """Initialize and return HuggingFace LLM endpoint."""
    _ensure_env_loaded()
    return HuggingFaceEndpoint(
        repo_id="mistralai/Mistral-7B-Instruct-v0.2",
    )


def get_chat_model():
    """Initialize and return ChatHuggingFace chat model."""
    llm_endpoint = get_llm_endpoint()
    return ChatHuggingFace(llm=llm_endpoint)


def get_tavily_search():
    """Initialize and return Tavily search tool."""
    _ensure_env_loaded()
    return TavilySearch(max_results=3)


def init_environment():
    """Explicitly load environment variables from .env file (optional,
    auto-loaded by functions).
    """
    load_dotenv(override=False)


def get_openai_chat_model(local: bool = True):
    """Initialize and return OpenAI chat model."""

    _ensure_env_loaded()

    if local:
        return ChatOpenAI(
            model_name=os.getenv("LOCAL_LLM_MODEL_NAME"),
            openai_api_key=os.getenv("LOCAL_API_KEY"),
            openai_api_base=os.getenv("LOCAL_BASE_URL"),
            temperature=0,
        )
    else:
        return ChatOpenAI(
            model_name=os.getenv("LLM_MODEL_NAME", "gpt-3.5-turbo"),
            openai_api_key=os.getenv("HUGGINGFACEHUB_API_TOKEN"),
            openai_api_base=os.getenv("OPENAI_BASE_URL"),
            temperature=0,
        )
