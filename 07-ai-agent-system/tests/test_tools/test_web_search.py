"""Tests for the web search tool with mocked HTTP responses."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.tools.builtin.web_search import WebSearchTool


@pytest.fixture
def search_tool():
    return WebSearchTool()


def _make_mock_response(data: dict) -> MagicMock:
    resp = MagicMock()
    resp.json.return_value = data
    resp.raise_for_status = MagicMock()
    return resp


@patch("src.tools.builtin.web_search.httpx.AsyncClient")
async def test_search_with_abstract(mock_client_cls, search_tool):
    mock_resp = _make_mock_response({
        "AbstractText": "Python is a high-level programming language.",
        "Heading": "Python (programming language)",
        "AbstractURL": "https://en.wikipedia.org/wiki/Python",
        "AbstractSource": "Wikipedia",
        "RelatedTopics": [],
    })
    mock_client = AsyncMock()
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)
    mock_client.get = AsyncMock(return_value=mock_resp)
    mock_client_cls.return_value = mock_client

    result = await search_tool.execute(query="Python programming language")
    assert result.success is True
    assert result.output["query"] == "Python programming language"
    assert len(result.output["results"]) >= 1
    assert "Python" in result.output["results"][0]["snippet"]


@patch("src.tools.builtin.web_search.httpx.AsyncClient")
async def test_search_no_results(mock_client_cls, search_tool):
    mock_resp = _make_mock_response({
        "AbstractText": "",
        "Heading": "",
        "AbstractURL": "",
        "AbstractSource": "",
        "RelatedTopics": [],
    })
    mock_client = AsyncMock()
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)
    mock_client.get = AsyncMock(return_value=mock_resp)
    mock_client_cls.return_value = mock_client

    result = await search_tool.execute(query="xyznonexistent123")
    assert result.success is True
    assert result.output["results"] == []


@patch("src.tools.builtin.web_search.httpx.AsyncClient")
async def test_search_related_topics(mock_client_cls, search_tool):
    mock_resp = _make_mock_response({
        "AbstractText": "",
        "Heading": "",
        "AbstractURL": "",
        "AbstractSource": "",
        "RelatedTopics": [
            {"Text": "Machine learning is a subset of AI.", "FirstURL": "https://example.com"},
            {"Text": "Deep learning uses neural networks.", "FirstURL": "https://example.com/2"},
        ],
    })
    mock_client = AsyncMock()
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)
    mock_client.get = AsyncMock(return_value=mock_resp)
    mock_client_cls.return_value = mock_client

    result = await search_tool.execute(query="AI", max_results=2)
    assert result.success is True
    assert len(result.output["results"]) == 2


@patch("src.tools.builtin.web_search.httpx.AsyncClient")
async def test_search_http_error(mock_client_cls, search_tool):
    import httpx

    mock_client = AsyncMock()
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)
    mock_client.get = AsyncMock(side_effect=Exception("Connection refused"))
    mock_client_cls.return_value = mock_client

    result = await search_tool.execute(query="test")
    assert result.success is False
    assert "Search error" in result.error


def test_tool_schema(search_tool):
    fn = search_tool.to_openai_function()
    assert fn["function"]["name"] == "web_search"
    assert "query" in fn["function"]["parameters"]["properties"]
