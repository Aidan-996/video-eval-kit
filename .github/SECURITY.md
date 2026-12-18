# Security Policy

## Reporting a vulnerability

Please open a private security advisory on GitHub or contact the maintainer via GitHub issues (if the issue is not sensitive).

## Handling API keys

- Never commit real API keys, tokens or signed video URLs.
- Use `${ENV_VAR}` placeholders in YAML configs; they are expanded at load time.
- Be aware that `out/votes.jsonl`, `out/scores/` and `out/cache.sqlite` may contain prompts, model outputs and API response metadata (including signed URLs). Redact before sharing output directories.
- The tool makes network requests only to endpoints configured in your YAML file and to the judge endpoint you configure.
