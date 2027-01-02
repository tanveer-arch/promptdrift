"""Unit tests for provider streaming execution and TTFT measurement."""

import asyncio

import pytest

from promptdrift.errors import ProviderBudgetExceededError
from promptdrift.models.config import ProviderConfig
from promptdrift.providers.mock import MockProvider
from promptdrift.providers.resilience import RequestBudget


def test_mock_provider_complete_stream_records_ttft():
    config = ProviderConfig(type="mock", model="mock-model")
    provider = MockProvider(config, ttft_delay_ms=25.0)

    res = provider.complete_stream("Hello world streaming", temperature=0.0, max_output_tokens=100)
    assert res.output == "Hello world streaming"
    assert res.ttft_ms is not None
    assert res.ttft_ms >= 20.0
    assert res.latency_ms >= res.ttft_ms
    assert res.provider == "mock"


def test_mock_provider_acomplete_stream_records_ttft():
    config = ProviderConfig(type="mock", model="mock-model")
    provider = MockProvider(config, ttft_delay_ms=15.0)

    res = asyncio.run(
        provider.acomplete_stream("Async stream prompt", temperature=0.0, max_output_tokens=100)
    )
    assert res.output == "Async stream prompt"
    assert res.ttft_ms is not None
    assert res.ttft_ms >= 10.0
    assert res.latency_ms >= res.ttft_ms


def test_mock_streaming_deducts_from_request_budget():
    budget = RequestBudget(2)
    config = ProviderConfig(type="mock", model="mock-model")
    provider = MockProvider(config, budget=budget)

    assert budget.remaining == 2
    res1 = provider.complete_stream("First stream", temperature=0.0, max_output_tokens=100)
    assert res1.output == "First stream"
    assert budget.remaining == 1

    res2 = provider.complete_stream("Second stream", temperature=0.0, max_output_tokens=100)
    assert res2.output == "Second stream"
    assert budget.remaining == 0

    with pytest.raises(ProviderBudgetExceededError):
        provider.complete_stream("Third stream should fail", temperature=0.0, max_output_tokens=100)


def test_streaming_fallback_when_ttft_zero_delay():
    config = ProviderConfig(type="mock", model="mock-model")
    provider = MockProvider(config, ttft_delay_ms=0.0)

    res = provider.complete_stream("Fast stream", temperature=0.0, max_output_tokens=50)
    assert res.output == "Fast stream"
    assert res.ttft_ms is not None
    assert res.ttft_ms >= 0.0


def test_openai_streaming_reassembly_and_ttft(monkeypatch):
    import httpx

    from promptdrift.providers.openai import OpenAIProvider

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-mock-key")
    stream_lines = [
        b'data: {"model": "gpt-4o", "choices": [{"delta": {"content": "Hello"}}]}\n\n',
        b'data: {"model": "gpt-4o", "choices": [{"delta": {"content": " streaming"}}]}\n\n',
        b'data: {"model": "gpt-4o", "choices": [{"delta": {"content": " world!"}}]}\n\n',
        b"data: [DONE]\n\n",
    ]

    def mock_stream(method, url, **kwargs):
        class MockStreamContext:
            def __enter__(self):
                return httpx.Response(
                    status_code=200,
                    content=b"".join(stream_lines),
                    request=httpx.Request("POST", str(url)),
                )

            def __exit__(self, *args):
                pass

        return MockStreamContext()

    monkeypatch.setattr("promptdrift.providers.openai.httpx.stream", mock_stream)
    config = ProviderConfig(type="openai", model="gpt-4o")
    provider = OpenAIProvider(config)
    res = provider.complete_stream("Say hello", temperature=0.0, max_output_tokens=50)
    assert res.output == "Hello streaming world!"
    assert res.ttft_ms is not None
    assert res.ttft_ms >= 0.0
    assert res.resolved_model == "gpt-4o"


def test_anthropic_streaming_reassembly_and_ttft(monkeypatch):
    import httpx

    from promptdrift.providers.anthropic import AnthropicProvider

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-mock-key")
    stream_lines = [
        b'data: {"type": "message_start", "message": {"model": "claude-3-5-sonnet"}}\n\n',
        b'data: {"type": "content_block_delta", "delta": {"text": "Anthropic "}}\n\n',
        b'data: {"type": "content_block_delta", "delta": {"text": "stream"}}\n\n',
        b'data: {"type": "message_stop"}\n\n',
    ]

    def mock_stream(method, url, **kwargs):
        class MockStreamContext:
            def __enter__(self):
                return httpx.Response(
                    status_code=200,
                    content=b"".join(stream_lines),
                    request=httpx.Request("POST", str(url)),
                )

            def __exit__(self, *args):
                pass

        return MockStreamContext()

    monkeypatch.setattr("promptdrift.providers.anthropic.httpx.stream", mock_stream)
    config = ProviderConfig(type="anthropic", model="claude-3-5-sonnet")
    provider = AnthropicProvider(config)
    res = provider.complete_stream("Stream message", temperature=0.0, max_output_tokens=50)
    assert res.output == "Anthropic stream"
    assert res.ttft_ms is not None
    assert res.ttft_ms >= 0.0
    assert res.resolved_model == "claude-3-5-sonnet"


def test_ollama_streaming_reassembly_and_ttft(monkeypatch):
    import httpx

    from promptdrift.providers.ollama import OllamaProvider

    stream_lines = [
        b'{"model": "llama3", "response": "Ollama ", "done": false}\n',
        b'{"model": "llama3", "response": "chunk", "done": true, "eval_count": 2}\n',
    ]

    def mock_stream(method, url, **kwargs):
        class MockStreamContext:
            def __enter__(self):
                return httpx.Response(
                    status_code=200,
                    content=b"".join(stream_lines),
                    request=httpx.Request("POST", str(url)),
                )

            def __exit__(self, *args):
                pass

        return MockStreamContext()

    monkeypatch.setattr("promptdrift.providers.ollama.httpx.stream", mock_stream)
    config = ProviderConfig(type="ollama", model="llama3")
    provider = OllamaProvider(config)
    res = provider.complete_stream("Stream prompt", temperature=0.0, max_output_tokens=50)
    assert res.output == "Ollama chunk"
    assert res.ttft_ms is not None
    assert res.ttft_ms >= 0.0
    assert res.resolved_model == "llama3"
    assert res.output_tokens == 2


def test_gemini_streaming_reassembly_and_ttft(monkeypatch):
    import httpx

    from promptdrift.providers.gemini import GeminiProvider

    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    stream_lines = [
        b'data: {"modelVersion": "gemini-2.0-flash", "candidates": [{"content": {"parts": [{"text": "Gemini "}]}}]}\n\n',
        b'data: {"modelVersion": "gemini-2.0-flash", "candidates": [{"content": {"parts": [{"text": "stream"}]}, "finishReason": "STOP"}]}\n\n',
    ]

    def mock_stream(method, url, **kwargs):
        class MockStreamContext:
            def __enter__(self):
                return httpx.Response(
                    status_code=200,
                    content=b"".join(stream_lines),
                    request=httpx.Request("POST", str(url)),
                )

            def __exit__(self, *args):
                pass

        return MockStreamContext()

    monkeypatch.setattr("promptdrift.providers.gemini.httpx.stream", mock_stream)
    config = ProviderConfig(type="gemini", model="gemini-2.0-flash")
    provider = GeminiProvider(config)
    res = provider.complete_stream("Stream prompt", temperature=0.0, max_output_tokens=50)
    assert res.output == "Gemini stream"
    assert res.ttft_ms is not None
    assert res.ttft_ms >= 0.0
    assert res.resolved_model == "gemini-2.0-flash"
    assert res.provider == "gemini"


def test_openai_streaming_preserves_usage_tokens(monkeypatch):
    import httpx

    from promptdrift.providers.openai import OpenAIProvider

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-mock-key")
    stream_lines = [
        b'data: {"model": "gpt-4o", "choices": [{"delta": {"content": "Hello"}}]}\n\n',
        b'data: {"model": "gpt-4o", "choices": [], "usage": {"prompt_tokens": 12, "completion_tokens": 5}}\n\n',
        b"data: [DONE]\n\n",
    ]

    def mock_stream(method, url, **kwargs):
        class MockStreamContext:
            def __enter__(self):
                return httpx.Response(
                    status_code=200,
                    content=b"".join(stream_lines),
                    request=httpx.Request("POST", str(url)),
                )

            def __exit__(self, *args):
                pass

        return MockStreamContext()

    monkeypatch.setattr("promptdrift.providers.openai.httpx.stream", mock_stream)
    config = ProviderConfig(type="openai", model="gpt-4o")
    provider = OpenAIProvider(config)
    res = provider.complete_stream("Say hello", temperature=0.0, max_output_tokens=50)
    assert res.input_tokens == 12
    assert res.output_tokens == 5


def test_openai_streaming_rejects_premature_eof(monkeypatch):
    import httpx

    from promptdrift.errors import ProviderTransportError
    from promptdrift.providers.openai import OpenAIProvider

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-mock-key")
    # Stream drops without [DONE]
    stream_lines = [
        b'data: {"model": "gpt-4o", "choices": [{"delta": {"content": "Incomplete"}}]}\n\n',
    ]

    def mock_stream(method, url, **kwargs):
        class MockStreamContext:
            def __enter__(self):
                return httpx.Response(
                    status_code=200,
                    content=b"".join(stream_lines),
                    request=httpx.Request("POST", str(url)),
                )

            def __exit__(self, *args):
                pass

        return MockStreamContext()

    monkeypatch.setattr("promptdrift.providers.openai.httpx.stream", mock_stream)
    config = ProviderConfig(type="openai", model="gpt-4o")
    provider = OpenAIProvider(config)
    with pytest.raises(ProviderTransportError, match="prematurely"):
        provider.complete_stream("Say hello", temperature=0.0, max_output_tokens=50)


def test_anthropic_streaming_handles_error_event(monkeypatch):
    import httpx

    from promptdrift.errors import ProviderRateLimitError
    from promptdrift.providers.anthropic import AnthropicProvider

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-mock-key")
    stream_lines = [
        b'data: {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}\n\n',
    ]

    def mock_stream(method, url, **kwargs):
        class MockStreamContext:
            def __enter__(self):
                return httpx.Response(
                    status_code=200,
                    content=b"".join(stream_lines),
                    request=httpx.Request("POST", str(url)),
                )

            def __exit__(self, *args):
                pass

        return MockStreamContext()

    monkeypatch.setattr("promptdrift.providers.anthropic.httpx.stream", mock_stream)
    config = ProviderConfig(type="anthropic", model="claude-3-5-sonnet")
    provider = AnthropicProvider(config)
    with pytest.raises(ProviderRateLimitError, match="rate-limited or overloaded"):
        provider.complete_stream("Stream prompt", temperature=0.0, max_output_tokens=50)


def test_gemini_streaming_rejects_safety_block(monkeypatch):
    import httpx

    from promptdrift.errors import ProviderResponseError
    from promptdrift.providers.gemini import GeminiProvider

    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    stream_lines = [
        b'data: {"candidates": [{"finishReason": "SAFETY", "content": {"parts": [{"text": "Blocked"}]}}]}\n\n',
    ]

    def mock_stream(method, url, **kwargs):
        class MockStreamContext:
            def __enter__(self):
                return httpx.Response(
                    status_code=200,
                    content=b"".join(stream_lines),
                    request=httpx.Request("POST", str(url)),
                )

            def __exit__(self, *args):
                pass

        return MockStreamContext()

    monkeypatch.setattr("promptdrift.providers.gemini.httpx.stream", mock_stream)
    config = ProviderConfig(type="gemini", model="gemini-2.0-flash")
    provider = GeminiProvider(config)
    with pytest.raises(ProviderResponseError, match="safety filter"):
        provider.complete_stream("Stream prompt", temperature=0.0, max_output_tokens=50)


def test_gemini_streaming_rejects_missing_text_parts(monkeypatch):
    import httpx

    from promptdrift.errors import ProviderResponseError
    from promptdrift.providers.gemini import GeminiProvider

    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    stream_lines = [
        b'data: {"candidates": [{"finishReason": "STOP"}]}\n\n',
    ]

    def mock_stream(method, url, **kwargs):
        class MockStreamContext:
            def __enter__(self):
                return httpx.Response(
                    status_code=200,
                    content=b"".join(stream_lines),
                    request=httpx.Request("POST", str(url)),
                )

            def __exit__(self, *args):
                pass

        return MockStreamContext()

    monkeypatch.setattr("promptdrift.providers.gemini.httpx.stream", mock_stream)
    config = ProviderConfig(type="gemini", model="gemini-2.0-flash")
    provider = GeminiProvider(config)
    with pytest.raises(ProviderResponseError, match="text parts"):
        provider.complete_stream("Stream prompt", temperature=0.0, max_output_tokens=50)
