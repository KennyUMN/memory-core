import importlib

import config


def _reload(monkeypatch, **env):
    for name in ("RERANK_API_KEY", "OPENROUTER_API_KEY", "SYNTH_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    return importlib.reload(config)


def test_rerank_key_prefers_its_own_var_and_synth_keeps_openrouter(monkeypatch):
    cfg = _reload(monkeypatch, RERANK_API_KEY="jay", OPENROUTER_API_KEY="or")
    assert cfg.RERANK_API_KEY == "jay"
    assert cfg.SYNTH_API_KEY == "or"


def test_rerank_key_falls_back_to_openrouter(monkeypatch):
    cfg = _reload(monkeypatch, OPENROUTER_API_KEY="or")
    assert cfg.RERANK_API_KEY == "or" and cfg.SYNTH_API_KEY == "or"


def teardown_module():
    importlib.reload(config)
