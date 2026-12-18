"""YAML configuration loading and validation."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

_ENV_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def expand_env(value: Any) -> Any:
    """Recursively expand ${VAR} placeholders using environment variables."""
    if isinstance(value, str):
        return _ENV_RE.sub(lambda m: os.environ.get(m.group(1), ""), value)
    if isinstance(value, list):
        return [expand_env(v) for v in value]
    if isinstance(value, dict):
        return {k: expand_env(v) for k, v in value.items()}
    return value


class PollConfig(BaseModel):
    """Polling settings for asynchronous video jobs."""

    url: str
    method: str = "GET"
    headers: dict[str, str] = Field(default_factory=dict)
    body: dict[str, Any] | None = None
    status_path: str = "status"
    done_values: list[str] = Field(default_factory=lambda: ["succeeded", "completed", "done"])
    failed_values: list[str] = Field(default_factory=lambda: ["failed", "error", "cancelled"])
    video_url_path: str = "video_url"
    video_encoding: Literal["url", "base64"] = "url"
    mode: Literal["poll", "sse"] = "poll"  # sse = stream text/event-stream updates
    cancel_url: str | None = None  # best-effort cancel endpoint, {{id}} template
    cancel_method: str = "POST"
    cancel_headers: dict[str, str] = Field(default_factory=dict)
    cancel_body: dict[str, Any] | None = None
    interval: float = 5.0
    timeout: float = 600.0


class ModelConfig(BaseModel):
    """One video model under test."""

    name: str
    adapter: Literal["http_generic", "mock"] = "http_generic"

    # http_generic settings
    endpoint: str | None = None
    method: str = "POST"
    provider: str | None = None  # vendor/provider key used for concurrency limits (defaults to model name)
    callback_url: str | None = None  # exposed to templates as {{callback_url}}
    params: dict[str, str] = Field(default_factory=dict)  # query string parameters
    headers: dict[str, str] = Field(default_factory=dict)
    body: dict[str, Any] = Field(default_factory=dict)
    body_format: Literal["json", "form", "multipart"] = "json"  # form = urlencoded, multipart = files + form fields
    files: dict[str, str] = Field(default_factory=dict)  # multipart files: field name -> file path (relative to config)
    response_mode: Literal["json", "binary"] = "json"  # binary = endpoint returns video bytes directly
    id_path: str | None = None
    result_path: str | None = None  # direct video URL/base64 in the create response
    result_encoding: Literal["url", "base64"] = "url"
    download_headers: dict[str, str] = Field(default_factory=dict)
    poll: PollConfig | None = None

    # metadata for cost estimates / reporting
    price_per_minute: float | None = None
    notes: str | None = None

    @model_validator(mode="after")
    def _validate_http(self) -> ModelConfig:
        if self.adapter == "http_generic":
            if not self.endpoint:
                raise ValueError(f"model '{self.name}': adapter http_generic requires 'endpoint'")
            if not self.result_path:
                if not self.id_path or not self.poll:
                    raise ValueError(
                        f"model '{self.name}': http_generic requires either 'result_path' "
                        "or both 'id_path' and 'poll'"
                    )
        return self


class JudgeConfig(BaseModel):
    """VLM judge settings (OpenAI-compatible chat completions endpoint)."""

    type: Literal["vlm", "mock"] = "mock"
    base_url: str = "https://api.openai.com/v1"
    api_key: str = ""
    model: str = "gpt-4o-mini"
    frames: int = 8
    frame_width: int = 320
    temperature: float = 0.0
    timeout: float = 120.0
    max_retries: int = 2
    repeats: int = 1  # number of independent judge samples per video/comparison
    max_concurrency: int | None = None  # optional cap on concurrent judge calls
    price_per_call: float | None = None  # optional USD per score/compare call, for cost estimates
    input_mode: Literal["frames", "video"] = "frames"  # video = send the clip itself to the judge
    video_part_type: str = "video_url"  # content part type used when input_mode=video
    max_video_mb: float = 20.0
    transcribe_audio: bool = False  # transcribe audio via OpenAI-compatible /audio/transcriptions
    audio_model: str = "whisper-1"
    audio_base_url: str | None = None  # defaults to base_url

    @field_validator("api_key")
    @classmethod
    def _strip_key(cls, v: str) -> str:
        return v.strip()

    @field_validator("repeats")
    @classmethod
    def _validate_repeats(cls, v: int) -> int:
        if v < 1:
            raise ValueError("judge.repeats must be >= 1")
        return v

    @model_validator(mode="after")
    def _validate_vlm(self) -> JudgeConfig:
        if self.type == "vlm" and not self.api_key:
            raise ValueError("judge.type=vlm requires judge.api_key (or env var expansion)")
        return self


class RunConfig(BaseModel):
    """Global run settings."""

    prompts_file: str = "prompts/prompts.jsonl"
    output_dir: str = "./out"
    concurrency: int = 2
    retries: int = 2
    retry_backoff: float = 5.0
    request_timeout: float = 600.0
    duration: int = 10
    aspect_ratio: str = "16:9"
    pairwise_max_pairs_per_prompt: int = 10
    max_score_calls: int | None = None
    max_battle_calls: int | None = None
    provider_concurrency: dict[str, int] = Field(default_factory=dict)
    elo_anchor: str | None = None
    n_boot: int = 500
    seed: int = 42


class Config(BaseModel):
    models: list[ModelConfig]
    judge: JudgeConfig = Field(default_factory=JudgeConfig)
    run: RunConfig = Field(default_factory=RunConfig)

    base_dir: Path = Path(".")

    @model_validator(mode="after")
    def _validate_models(self) -> Config:
        names = [m.name for m in self.models]
        if not names:
            raise ValueError("config must define at least one model")
        if len(set(names)) != len(names):
            raise ValueError("model names must be unique")
        return self

    def resolve(self, p: str | Path) -> Path:
        path = Path(p)
        return path if path.is_absolute() else (self.base_dir / path).resolve()

    @property
    def prompts_path(self) -> Path:
        return self.resolve(self.run.prompts_file)

    @property
    def output_path(self) -> Path:
        return self.resolve(self.run.output_dir)

    def model(self, name: str) -> ModelConfig:
        for m in self.models:
            if m.name == name:
                return m
        raise KeyError(name)


def load_config(path: str | Path) -> Config:
    p = Path(path).resolve()
    raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    raw = expand_env(raw)
    raw.setdefault("base_dir", p.parent)
    # base_dir is a runtime-only field; accept it explicitly
    cfg = Config.model_validate(raw)
    # resolve multipart file paths relative to the config file directory
    for m in cfg.models:
        if m.files:
            m.files = {k: str(cfg.resolve(v)) for k, v in m.files.items()}
    return cfg
