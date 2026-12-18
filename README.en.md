# video-eval-kit

Evaluation toolkit for AI video generation models: **batch generation → objective probes → blind VLM judging / pairwise battles → Elo & weighted-score rankings → reports**.

Methodology follows the common approach of public video leaderboards (Artificial Analysis, LMArena):

- Blind pairwise comparisons fitted with Bradley-Terry / Elo (MM algorithm), with cluster-bootstrap 95% CIs and rank ranges;
- Pointwise rubric scoring across 10 dimensions (physics, composition, anatomy, lighting/materials, multi-scene narrative, camera control, text rendering, temporal consistency, audio sync, dialogue/lip-sync) with weighted overall and grouped breakdowns;
- Objective probes for resolution, duration, audio track, black/frozen-frame ratios;
- Judge inputs never contain model names; pairwise presentation order is randomized; generation results are cached with config fingerprints.

> This is a framework only: it ships no vendor API keys and does not claim any leaderboard's authority — results depend on your prompts, judge and sample size.

## Install

```bash
cd video-eval-kit
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"
# Install ffmpeg/ffprobe for real mp4 probing and frame extraction
# (GIF/WebP fall back to Pillow when ffmpeg is absent)
```

## Quick start (offline mock, no API keys)

```bash
video-eval run    -c config.mock.yaml --limit 5
video-eval score  -c config.mock.yaml --limit 5
video-eval battle -c config.mock.yaml --limit 5
video-eval rank   -c config.mock.yaml
# Outputs: out_mock/report.json, out_mock/leaderboard.md, out_mock/leaderboard.html
```

## Connecting real models

Copy `config.example.yaml`:

1. `models[].endpoint / headers / body / result_path` or `id_path + poll` — follow your vendor's API docs. Supported shapes: sync URL, sync base64, sync binary, async job + polling; JSON, form-urlencoded or multipart request bodies; custom query params and download headers.
2. `judge`: any OpenAI-compatible chat/completions endpoint that accepts `image_url` inputs.
3. Inject secrets with `${ENV_VAR}` placeholders.
4. Optional: `provider` + `run.provider_concurrency` per-vendor concurrency limits; `judge.repeats` for multiple judge samples; `judge.price_per_call` + `--dry-run` / `--max-calls` for cost control.

```bash
export EXAMPLE_VIDEO_API_KEY=...
export JUDGE_API_KEY=...
video-eval validate -c config.yaml
video-eval run    -c config.yaml --limit 2
video-eval score  -c config.yaml
video-eval battle -c config.yaml
video-eval rank   -c config.yaml
```

## Tests

```bash
pytest -q
ruff check .
mypy src
```

All tests are offline; no API keys required. See [CONTRIBUTING.md](.github/CONTRIBUTING.md) and [SECURITY.md](.github/SECURITY.md).

## License

MIT — see [LICENSE](LICENSE).
