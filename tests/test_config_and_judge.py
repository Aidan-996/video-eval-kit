from __future__ import annotations

import pytest

from video_eval.config import Config, expand_env, load_config
from video_eval.judges.vlm_judge import _to_float, parse_json_object

REPO = __import__("pathlib").Path(__file__).resolve().parents[1]


def test_expand_env(monkeypatch):
    monkeypatch.setenv("MY_TOKEN", "secret123")
    data = {"a": "Bearer ${MY_TOKEN}", "b": ["x${MY_TOKEN}y"], "c": 1}
    out = expand_env(data)
    assert out == {"a": "Bearer secret123", "b": ["xsecret123y"], "c": 1}


def test_load_mock_config():
    cfg = load_config(REPO / "config.mock.yaml")
    assert [m.name for m in cfg.models] == ["mock-alpha", "mock-beta", "mock-gamma"]
    assert cfg.prompts_path.exists()
    assert cfg.output_path.name == "out_mock"


def test_http_model_requires_endpoint():
    with pytest.raises(Exception):
        Config.model_validate({"models": [{"name": "x", "adapter": "http_generic"}]})


def test_vlm_judge_requires_key():
    with pytest.raises(Exception):
        Config.model_validate(
            {"models": [{"name": "m", "adapter": "mock"}], "judge": {"type": "vlm", "api_key": ""}}
        )


def test_parse_json_object_variants():
    assert parse_json_object('{"winner": "A"}') == {"winner": "A"}
    assert parse_json_object('```json\n{"winner": "B", "rationale": "x"}\n```')["winner"] == "B"
    assert parse_json_object('reason: [{"winner": "tie"}]')["winner"] == "tie"
    with pytest.raises(ValueError):
        parse_json_object("no json here")
    with pytest.raises(ValueError):
        parse_json_object("")


def test_to_float():
    assert _to_float("7.5") == 7.5
    assert _to_float(12) == 10.0
    assert _to_float(None) is None
    assert _to_float(True) is None
