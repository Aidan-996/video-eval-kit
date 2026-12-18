# Contributing

Thanks for taking a look at `video-eval-kit`!

## Development setup

```bash
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"
pytest -q
ruff check .
mypy src
```

All tests are offline; no API keys are required.

## Guidelines

- Keep changes focused and add tests for new behaviour.
- Update `README.md` / `config.example.yaml` when adding config fields or CLI flags.
- Never commit real API keys or generated outputs (`out/`, `out_mock/` are gitignored).
- Use environment variable substitution (`${MY_API_KEY}`) in config examples.
- Run `ruff check .` and `mypy src` before opening a pull request.

## Adding a video model adapter

1. Add config fields to `src/video_eval/config.py`.
2. Implement the adapter in `src/video_eval/adapters/` and register it in `adapters/__init__.py`.
3. Add an offline test using `httpx.MockTransport`.
4. Make sure `adapter_fingerprint` in `runner.py` covers the new fields so caches invalidate.
