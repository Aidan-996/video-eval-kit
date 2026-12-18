# video-eval-kit

AI 视频生成模型测评工具箱：**批量生成 → 客观探针 → 盲评打分/两两对比 → Elo/加权分排名 → 报告**。

方法论参考公开视频榜单（Artificial Analysis、LMArena）的通用做法：
- 两两盲测 + Bradley-Terry / Elo（MM 算法拟合），bootstrap 95% 置信区间与排名区间；
- 点式评分按维度（物理/构图/人体/光照/一致性/镜头/文字/音画同步/口型）打 0–10 分并做加权与分组统计；
- 客观探针记录分辨率、时长、音轨、黑帧/冻结帧占比；
- 裁判输入不含模型名，两两对比随机出场顺序，生成结果带缓存避免重复付费。

> 这只是工具框架，不内置任何厂商 API key，也不保证任何榜单的“权威性”——分数取决于你选的提示词、裁判和样本量。

## 安装

```bash
cd video-eval-kit
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"
# 可选：安装 ffmpeg/ffprobe 以支持真实 mp4 抽帧与探针（无 ffmpeg 时 GIF 走 Pillow 回退）
```

## 快速开始（离线 mock，无需 API key）

```bash
video-eval run    -c config.mock.yaml --limit 5
video-eval score  -c config.mock.yaml --limit 5
video-eval battle -c config.mock.yaml --limit 5
video-eval rank   -c config.mock.yaml
# 输出：out_mock/report.json、out_mock/leaderboard.md、out_mock/leaderboard.html
```

## 接入真实模型

复制 `config.example.yaml` 并修改：

1. `models[].endpoint / headers / body / result_path` 或 `id_path + poll`：按厂商 API 文档配置；`{{prompt}}`、`{{id}}` 会被替换。
2. `judge`：任意 OpenAI 兼容、支持图片输入的 chat/completions 端点（`base_url` / `api_key` / `model`）。
3. 用环境变量注入密钥：`Authorization: "Bearer ${YOUR_API_KEY}"`。

```bash
export EXAMPLE_VIDEO_API_KEY=...
export JUDGE_API_KEY=...
video-eval run    -c config.yaml --limit 2          # 先小规模冒烟
video-eval run    -c config.yaml --dry-run          # 只统计待生成数量与预估费用
video-eval score  -c config.yaml --dry-run          # 预估评分调用量与裁判费用
video-eval score  -c config.yaml --max-calls 20     # 限量评分，控制裁判花费
video-eval battle -c config.yaml --dry-run          # 预估对比对数与费用
video-eval battle -c config.yaml                    # 盲测两两对比（写入 votes.jsonl）
video-eval rank   -c config.yaml                    # 拟合 Elo + 输出报告
```

`video-eval report -c config.yaml` 可从已有 `report.json` 重新渲染 Markdown/HTML。

## 配置要点

| 字段 | 说明 |
|---|---|
| `models[].adapter` | `http_generic`（通用 REST，支持同步/异步轮询）或 `mock` |
| `models[].price_per_minute` | 可选，仅用于 `--dry-run` 费用预估 |
| `judge.type` | `vlm`（OpenAI 兼容 VLM）或 `mock` |
| `judge.frames` | 每条视频抽多少帧拼图送裁判 |
| `judge.repeats` | 每条视频/每次对比调用裁判的次数；点式取均分，两两取多数票（并列算平局） |
| `judge.price_per_call` | 可选，每次裁判调用的预估单价（USD），用于 `--dry-run` |
| `judge.input_mode` | `frames`（默认，抽帧拼图）或 `video`（把视频本身以 data URI 发给支持视频输入的裁判） |
| `judge.video_part_type` | `input_mode=video` 时 content part 的类型名，默认 `video_url` |
| `judge.max_video_mb` | `input_mode=video` 时单文件大小上限（默认 20MB） |
| `judge.transcribe_audio` | 是否调用 OpenAI 兼容 `/audio/transcriptions` 转写音轨并把文本提供给裁判 |
| `judge.audio_model` / `judge.audio_base_url` | 转写模型（默认 `whisper-1`）与端点（默认复用 `base_url`） |
| `run.pairwise_max_pairs_per_prompt` | 每条提示词最多对比多少对模型 |
| `run.max_score_calls` / `run.max_battle_calls` | 可选，单次 `score` / `battle` 的裁判调用上限，命令行 `--max-calls` 可覆盖 |
| `run.elo_anchor` | 固定 1000 分的锚点模型名；为空则所有模型均值为 1000 |
| `run.n_boot` | bootstrap 次数（CI 与排名区间；按 prompt 做 cluster bootstrap） |

视频模型适配（`http_generic`）还支持：

| 字段 | 说明 |
|---|---|
| `params` | 查询字符串参数（支持 `{{prompt}}` 模板） |
| `body_format` | `json`（默认）或 `form`（application/x-www-form-urlencoded） |
| `response_mode` | `json`（默认）或 `binary`（接口直接返回视频字节） |
| `result_encoding` / `poll.video_encoding` | `url`（默认）或 `base64`（响应字段里是 base64 / data URI 视频） |
| `download_headers` | 下载视频 URL 时附带的请求头（部分 CDN 需要鉴权） |
| `callback_url` | 暴露给模板 `{{callback_url}}` 的回调地址 |
| `poll.mode` | `poll`（默认轮询）或 `sse`（按 `text/event-stream` 读取状态事件） |
| `poll.cancel_url` | 可选取消接口（`{{id}}` 模板），超时或任务失败时尽力调用 |
| `body_format: multipart` + `files` | 以 multipart 表单上传本地文件（如首帧图），字段名 → 文件路径（相对配置文件目录） |
| `provider` | 厂商/渠道标识，用于按 provider 限流；默认用模型名 |
| `run.provider_concurrency` | 按 provider 设置并发上限的映射，例如 `{openai: 2, kling: 1}` |

参见 [CONTRIBUTING.md](.github/CONTRIBUTING.md) 和 [SECURITY.md](.github/SECURITY.md)。

> 缓存失效：生成缓存键包含适配器配置指纹（endpoint/body/headers/poll 等），评分与投票记录绑定“提示词文本 + 裁判配置”指纹；修改提示词、换裁判或改模型配置后会自动重新生成/评分，旧记录不会混入报告。
>
> 配对调度：`battle` 会优先选择能把模型对比图连通的对局（基于已有同指纹投票做并查集 + 生成森林），再随机填满每条提示词的配额；多模型时不会因为随机抽样导致对比图断裂。
>
> 限流重试：视频 API 与 VLM 裁判遇到 429/503 时会读取 `Retry-After` 等待后重试（HTTP 日期格式也支持），无该响应头时按指数退避。

## 目录结构

```
src/video_eval/
  config.py              # YAML 配置 + pydantic 校验 + ${ENV} 展开
  cache.py               # SQLite 缓存，断点续跑
  http_retry.py          # 429/503 + Retry-After 重试
  runner.py              # 兼容门面（转发到 pipeline）
  pipeline/              # 编排层，按阶段拆分
    state.py             # Prompt / 路径 / 生成记录辅助
    fingerprints.py      # 适配器 / 裁判 / 评分指纹
    planning.py          # 连通性优先的配对调度
    generation.py        # 批量生成 + provider 并发限制
    scoring.py           # 点式 VLM 评分
    battles.py           # 两两盲测投票
    ranking.py           # Elo / 聚合排名与报告数据
    probes_summary.py    # 探针与耗时统计
  adapters/              # base / templates / http_generic / mock
  probes/                # media（Pillow 回退）/ ffmpeg（ffprobe/ffmpeg）
  judges/                # scheme / frames / json_parse / vlm_prompts / vlm_judge / mock
  stats/                 # aggregate（cluster bootstrap）/ bradley_terry（Elo + 排名区间）
  report.py              # 报告门面 -> report_tables / render_md / render_html
  cli/                   # Typer 子命令按职责拆分：generate / evaluate / report / utils
prompts/prompts.jsonl    # 100 条提示词，10 个 use_case × 10 个 capability 完全均衡
tests/                   # 离线 pytest
```

报告除整体 Elo 与点式总分外，还会按 `use_case` / `capability` 分组给出盲测 Elo 与加权总分（数据不足的分组自动跳过），并在探针表中记录每个模型的平均生成耗时；同时输出**显著性检验**（Elo 差异与点式加权分差异的 bootstrap 配对差、P(A>B)）与**裁判一致性**（重复采样标准差、多数一致率）。

人工盲测投票界面：

```bash
video-eval serve -c config.yaml --port 8000
# 浏览器打开 http://127.0.0.1:8000，对同一提示词的两个视频盲投 A/B/平局/跳过
```

投票会以 `source: human` 写入 `votes.jsonl`，与自动裁判投票共用同一套 Elo 拟合与报告。

## 输出产物

```
out/
  cache.sqlite           # 生成与失败记录
  videos/<model>/<prompt_id>.*
  scores/<model>/<prompt_id>.json   # 每条视频的维度评分、理由与指纹
  votes.jsonl            # 盲测投票（含展示顺序与指纹，可审计）
  report.json            # 完整排名数据
  leaderboard.md / leaderboard.html
```

## 测试与检查

```bash
pytest -q
ruff check .
mypy src
```

全部离线，不需要 API key。`pre-commit` 配置见 `.pre-commit-config.yaml`。

## 局限

- 点式评分依赖 VLM 裁判，存在偏差（偏好、位置、风格偏差）。
- **VLM 裁判目前只输入抽帧拼图（无音频）**，因此 `audio_sync` / `dialogue_lipsync` 两个维度固定记为 `null`，不参与加权均分；需要真实评音画同步时，应人工复核或接入支持音频的裁判。
- **真实 mp4/webm 视频需要本机安装 ffmpeg/ffprobe**；缺失时 `score` / `battle` 会在调用裁判前直接报 `MediaToolMissingError`，避免对着空帧瞎打分。GIF/WebP 等可走 Pillow 离线回退。
- `run.request_timeout` 控制模型 API 请求与视频下载超时（默认 600s）；异步轮询总时长由 `poll.timeout` 控制。
- Elo 要求模型之间对比图连通、样本量足够，否则置信区间会很宽；报告会标注不连通警告。bootstrap 已改为按 prompt（cluster）重采样，但同一提示词内的多对模型选票仍存在相关性，样本很小时置信区间仍应谨慎解读。
- 提示词集规模、采样与去偏策略会显著影响排名结论，公开榜单化需扩大样本并做提示词分层。

## 许可证

MIT — 见 [LICENSE](LICENSE)。
