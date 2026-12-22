"""Router logic tests — retry, fallback, cost accounting (mocked, no network)."""

from types import SimpleNamespace

import litellm
import pytest
from src.models.debate import SystemConfig
from src.router import LiteLLMRouter, RouterError


def _agent() -> SystemConfig:
    return SystemConfig(
        agent_id=5,
        archetype="Le Non-Aligne",
        provider="groq",
        model="groq/primary-model",
        is_local=False,
        fallback_model="cerebras/fallback-model",
        system_prompt="Ni Est ni Ouest.",
    )


def _fake_response(content: str = "ok", pt: int = 10, ct: int = 5):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        usage=SimpleNamespace(prompt_tokens=pt, completion_tokens=ct),
    )


@pytest.fixture(autouse=True)
def _stub_cost(monkeypatch):
    monkeypatch.setattr(litellm, "completion_cost", lambda completion_response: 0.001)


@pytest.fixture
def router() -> LiteLLMRouter:
    # No real settings/keys needed; base_delay tiny so retries don't slow tests.
    return LiteLLMRouter(settings=_dummy_settings(), max_retries=3, base_delay=0.0)


def _dummy_settings():
    # Minimal stand-in: populate_provider_env just reads attrs (all None here).
    from src.settings import Settings

    return Settings(_env_file=None)


async def test_primary_success(monkeypatch, router):
    async def fake_acompletion(**kwargs):
        assert kwargs["model"] == "groq/primary-model"
        return _fake_response("primary answer")

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)

    result = await router.complete(_agent(), "q", temperature=0.7, max_tokens=100)

    assert result.content == "primary answer"
    assert result.used_fallback is False
    assert result.retries == 0
    assert result.input_tokens == 10
    assert result.output_tokens == 5
    assert result.cost_usd == pytest.approx(0.001)


async def test_retries_then_succeeds(monkeypatch, router):
    calls = {"n": 0}

    async def fake_acompletion(**kwargs):
        calls["n"] += 1
        if calls["n"] < 3:  # fail twice, succeed on the 3rd
            raise RuntimeError("transient 503")
        return _fake_response("recovered")

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)

    result = await router.complete(_agent(), "q", temperature=0.7, max_tokens=100)

    assert result.content == "recovered"
    assert result.used_fallback is False
    assert result.retries == 2


async def test_falls_back_when_primary_exhausted(monkeypatch, router):
    async def fake_acompletion(**kwargs):
        if kwargs["model"] == "groq/primary-model":
            raise RuntimeError("primary down")
        return _fake_response("from fallback")

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)

    result = await router.complete(_agent(), "q", temperature=0.7, max_tokens=100)

    assert result.content == "from fallback"
    assert result.used_fallback is True


async def test_all_models_fail_raises(monkeypatch, router):
    async def fake_acompletion(**kwargs):
        raise RuntimeError("everything is down")

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)

    with pytest.raises(RouterError):
        await router.complete(_agent(), "q", temperature=0.7, max_tokens=100)


async def test_json_mode_passes_response_format(monkeypatch, router):
    seen = {}

    async def fake_acompletion(**kwargs):
        seen.update(kwargs)
        return _fake_response("{}")

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)

    await router.complete(_agent(), "q", temperature=0.7, max_tokens=100, json_mode=True)
    assert seen["response_format"] == {"type": "json_object"}


def _vertex_agent() -> SystemConfig:
    return _agent().model_copy(
        update={"provider": "vertex", "model": "vertex/gemini-3.5-flash", "fallback_model": None}
    )


def _vertex_settings(**extra):
    from src.settings import Settings

    return Settings(_env_file=None, vertex_api_key="k", vertex_project="proj", **extra)


async def test_vertex_model_targets_the_vertex_endpoint(monkeypatch):
    router = LiteLLMRouter(settings=_vertex_settings(), base_delay=0.0)
    seen = {}

    async def fake_acompletion(**kwargs):
        seen.update(kwargs)
        return _fake_response("{}")

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)

    result = await router.complete(_vertex_agent(), "q", temperature=0.7, max_tokens=100)

    assert seen["model"] == "gemini/gemini-3.5-flash"
    assert seen["api_key"] == "k"
    assert seen["api_base"] == (
        "https://aiplatform.googleapis.com/v1/projects/proj/locations/global/publishers/google"
    )
    assert result.model == "vertex/gemini-3.5-flash"


def test_vertex_regional_location_uses_regional_host():
    router = LiteLLMRouter(settings=_vertex_settings(vertex_location="europe-west1"))
    target = router._vertex_target("vertex/gemini-3.5-flash")
    assert target["api_base"].startswith("https://europe-west1-aiplatform.googleapis.com/")
    assert "/locations/europe-west1/" in target["api_base"]


async def test_vertex_without_key_fails_without_calling(monkeypatch):
    from src.settings import Settings

    # Explicit None so a key exported in the shell cannot leak into the test.
    settings = Settings(_env_file=None, vertex_api_key=None, vertex_project=None)
    router = LiteLLMRouter(settings=settings, base_delay=0.0)
    calls = {"n": 0}

    async def fake_acompletion(**kwargs):
        calls["n"] += 1
        return _fake_response("{}")

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)

    with pytest.raises(RouterError, match="VERTEX_API_KEY"):
        await router.complete(_vertex_agent(), "q", temperature=0.7, max_tokens=100)
    assert calls["n"] == 0


async def test_local_model_targets_the_local_server(monkeypatch):
    from src.settings import Settings

    settings = Settings(_env_file=None, local_llm_base_url="http://127.0.0.1:11434/v1")
    router = LiteLLMRouter(settings=settings, base_delay=0.0)
    seen = {}

    async def fake_acompletion(**kwargs):
        seen.update(kwargs)
        return _fake_response("{}")

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    agent = _agent().model_copy(update={"model": "local/llama3.1:8b", "fallback_model": None})
    result = await router.complete(agent, "q", temperature=0.7, max_tokens=100)

    assert seen["model"] == "openai/llama3.1:8b"
    assert seen["api_base"] == "http://127.0.0.1:11434/v1"
    assert result.model == "local/llama3.1:8b"


async def test_local_model_without_url_fails(monkeypatch):
    from src.settings import Settings

    settings = Settings(_env_file=None, local_llm_base_url=None)
    router = LiteLLMRouter(settings=settings, base_delay=0.0)
    agent = _agent().model_copy(update={"model": "local/x", "fallback_model": None})
    with pytest.raises(RouterError, match="LOCAL_LLM_BASE_URL"):
        await router.complete(agent, "q", temperature=0.7, max_tokens=100)


async def test_vertex_gets_a_longer_retry_ladder(monkeypatch):
    router = LiteLLMRouter(settings=_vertex_settings(), max_retries=3, base_delay=0.0)
    calls = {"n": 0}

    async def fake_acompletion(**kwargs):
        calls["n"] += 1
        if calls["n"] < 5:  # 4 transient 429s: more than the default 3 attempts
            raise RuntimeError("429 Resource exhausted")
        return _fake_response("ok")

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)

    result = await router.complete(_vertex_agent(), "q", temperature=0.7, max_tokens=100)
    assert result.content == "ok"
    assert result.retries == 4
