from __future__ import annotations

from pse.runtime.closed_api_agent import ClosedAPIAgent, _build_responses_url


class DummyDependency:
    pass


def test_build_responses_url_normalizes_supported_bases():
    assert _build_responses_url("http://127.0.0.1:18080") == "http://127.0.0.1:18080/v1/responses"
    assert _build_responses_url("http://127.0.0.1:18080/v1") == "http://127.0.0.1:18080/v1/responses"
    assert _build_responses_url("https://ai4m6.openai.azure.com/openai/v1/") == "https://ai4m6.openai.azure.com/openai/v1/responses"


def test_agent_reads_api_key_from_environment(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    agent = ClosedAPIAgent(
        api_base="http://127.0.0.1:18080",
        steering=DummyDependency(),
        verifier=DummyDependency(),
        collector=DummyDependency(),
        replay_buffer=DummyDependency(),
    )

    assert agent.api_key == "test-key"
    assert agent._responses_url == "http://127.0.0.1:18080/v1/responses"
