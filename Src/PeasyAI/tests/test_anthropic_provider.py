"""Anthropic provider request and response handling, with a stub client (no network)."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from core.llm.anthropic_direct import AnthropicProvider, resolve_max_tokens
from core.llm.base import LLMConfig, Message, MessageRole, ProviderError


class StubStream:
    def __init__(self, response):
        self._response = response

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get_final_message(self):
        return self._response


def run_provider(content, stop_reason="end_turn", max_tokens=4096):
    sent = {}
    response = SimpleNamespace(
        content=content,
        stop_reason=stop_reason,
        usage=SimpleNamespace(input_tokens=3, output_tokens=5),
    )

    def stream(**kwargs):
        sent.update(kwargs)
        return StubStream(response)

    provider = AnthropicProvider({"api_key": "test-key"})
    provider._client = SimpleNamespace(messages=SimpleNamespace(stream=stream))
    result = provider.complete(
        [Message(role=MessageRole.USER, content="hi")], LLMConfig(max_tokens=max_tokens)
    )
    return result, sent


THINKING = SimpleNamespace(type="thinking", thinking="")


class TestAnthropicProvider(unittest.TestCase):
    def test_text_is_read_past_a_leading_thinking_block(self):
        result, _ = run_provider([THINKING, SimpleNamespace(type="text", text="machine A {}")])
        self.assertEqual(result.content, "machine A {}")

    def test_default_request_is_valid_for_opus_5_6(self):
        _, sent = run_provider([SimpleNamespace(type="text", text="ok")])
        self.assertEqual(sent["model"], "claude-opus-5-6")
        self.assertEqual(sent["max_tokens"], 64000)
        for rejected in ("temperature", "top_p", "top_k", "thinking"):
            self.assertNotIn(rejected, sent)

    def test_other_models_keep_the_old_cap(self):
        self.assertEqual(resolve_max_tokens("claude-opus-4-6", 20000), 8192)
        self.assertEqual(resolve_max_tokens("claude-opus-4-6", 2048), 2048)

    def test_refusal_is_an_error_not_an_empty_file(self):
        with self.assertRaisesRegex(ProviderError, "declined"):
            run_provider([], stop_reason="refusal")


if __name__ == "__main__":
    unittest.main()
