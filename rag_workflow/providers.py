"""Live Google Gemini and Tavily providers.

Imports are delayed so offline tests and graph inspection do not need either
integration package or any API key.
"""

from __future__ import annotations


def create_llm(model: str):
    """Create the chat model used for rewriting, grading and answering."""
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(model=model)


def create_embeddings(model: str):
    """Create the embedding model used to index and search the PDF."""
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    return GoogleGenerativeAIEmbeddings(model=model)


def create_web_search(max_results: int):
    """Create the Tavily web search tool."""
    from langchain_tavily import TavilySearch

    return TavilySearch(max_results=max_results)
