# Telemetry, metrics, and zero-overhead mode

## Storage and telemetry presets

Configure these variables in Cell 1 of `notebooks/colab_serve.ipynb`:

| Preset | `USE_DRIVE` | `ENABLE_ANALYTICS` | `LOG_STORAGE` | Drive OAuth? | Behavior |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Max Speed / Zero-OAuth** | `False` | `False` | *(ignored)* | No | Direct `hf_xet` to `/content`, zero-overhead proxy fast path, no logs written. |
| **Benchmark + Drive Logs** | `False` | `True` | `"drive"` | Yes | Fast `/content` model download and persistent redacted logs plus `runs_index.jsonl` on Drive. |
| **Benchmark Zero-OAuth + Zip Download** | `False` | `True` | `"none"` | No | Full telemetry in `/content/logs/<run_id>`. Run Cell 6 to download a redacted `.zip`. |

## Files written when `ENABLE_ANALYTICS = True`

`SessionLogManager` writes structured, redacted telemetry under `/content/logs/<run_id>/` (and mirrors every file atomically to `/content/drive/MyDrive/colab-llm/logs/runs/<run_id>/` when `LOG_STORAGE == "drive"`, guarding counters, timings, resource snapshots, and event appends with a lock):

- **`requests_metrics.jsonl`.** One JSON record per inference request (`schema_version: 1`): `endpoint`, `model`, `stream`, `status_code`, `ttft_ms` (first `content`, `reasoning_content`, `tool_calls`, `function_call`, or `text` chunk), `total_duration_ms`, `cached_input_tokens`, `prompt_eval_tokens`, `input_tokens_total`, `output_tokens`, `cache_hit_rate_pct`, `prompt_eval_ms`, `eval_ms`, `prompt_eval_tok_s`, `eval_tok_s`, `finish_reason`, `client_disconnected`.
- **`run_summary.json`.** Session metadata, static `hardware` profile (CPU, RAM, GPU, disk), `resource_snapshots` (`startup`, `after_server_ready`, `before_stop`), redacted `llama_cmd` (`llama-server` or `strata launch`), per-phase startup timings (`cell0_bootstrap`, `llama_bin` / `strata_bin`, `cloudflared_bin`, `tunnel_prestart`, `model_download`, `model_stage`, `cell3_total`, `server_ready`, `tunnel_auth`, `cell4_total`), runtime counters (`server_restarts`, `tunnel_restarts`, `proxy_restarts`, `upstream_errors`, `sse_keepalives`, `client_disconnects`), parsed `llama_metrics` (including MTP `mtp_accepted_tokens_total`, `mtp_generated_tokens_total`, `mtp_acceptance_rate_avg`, `mtp_mean_len_avg`), aggregated `request_metrics`, and for Strata `engine_metrics`.
- **`runs_index.jsonl`.** Append-only cross-run index written at `startup` and `final` sync when `LOG_STORAGE == "drive"`.
- **`session_events.jsonl`.** Timestamped lifecycle and timing events.
- **Server log.** `llama-server.log` for `llama.cpp`. For Strata, `strata-launch.log` holds the `strata launch` start-up report.
- **Strata's own logs (`ENGINE = "strata"`).** At every sync the run folder receives redacted copies of Strata's state-folder files, prefixed `strata-`: run config (`<name>.json`), setup log, engine log (`<name>.engine.log`), and server log (`<profile>.server.log`), the last 20 MB of each. `engine_metrics.json` keeps the latest `GET /metrics` reading (engine, totals, recent requests, hardware), and `run_summary.json` stores `engine` and `totals` under `engine_metrics`. Strata's API request monitor stays off and is never read.

Throughput aggregation uses token-weighted averages (`sum(tokens) / sum(ms / 1000)`) and filters out short samples (`MIN_PROMPT_MS = 50.0`, `MIN_EVAL_MS = 50.0`, `MIN_THROUGHPUT_TOKENS = 2`) to prevent skewed tok/s spikes.

## RAM-aware tuning

`compute_autotune_decision()` sets `--cache-ram 0` when effective available RAM is unknown or `< 20.0 GiB` (e.g. Colab Free T4), and scales `--cache-ram` to `4096`, `8192`, or `16384` MiB on High-RAM runtimes based on residual RAM. PLE page-cache prewarming was removed because `llama-server` already reads PLE tensors eagerly when `lazy_mode == "off"`. See [architecture.md](architecture.md#runtime-auto-tuning-srccolab_llmautotunepy-srccolab_llmserverpy) for exact thresholds.

## Privacy and zero-overhead mode

No user prompts, system messages, or model completions are logged or stored. Setting `ENABLE_ANALYTICS = False` disables logging, telemetry parsing, `stream_options.include_usage` injection, Drive log sync, and `.zip` export, and enables the zero-overhead proxy fast path.

## Recommended end-to-end benchmark prompt

To test a served model under sustained generation load without triggering short-sample filtering, run Google AI's Voxel Pagoda prompt ([source](https://x.com/GoogleAI/status/1951284436739260452)):

```text
Design and create a very creative, elaborate, and detailed voxel art scene of a pagoda in a beautiful garden with trees, including some cherry blossoms. Make the scene impressive and varied and use colorful voxels. Use whatever libraries to get this done but make sure I can paste it all into a single HTML file and open it in Chrome.
```

It produces a long, self-contained HTML/JS output that exercises sustained token generation and gives a visual sanity check in Chrome.

## Related docs

- [Architecture](architecture.md)
- [Engines and notebook cells](engines.md)
