# Telemetry, metrics, and zero-overhead mode

## Storage and telemetry presets

Configure these variables in Cell 1 of `notebooks/colab_serve.ipynb`:

| Preset | `USE_DRIVE` | `ENABLE_ANALYTICS` | `LOG_STORAGE` | Drive OAuth? | Behavior |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Max Speed / Zero-OAuth** | `False` | `False` | *(ignored)* | No | Direct `hf_xet` to `/content`, zero-overhead proxy fast path, no logs written. |
| **Benchmark + Drive Logs** | `False` | `True` | `"drive"` | Yes | Fast `/content` model download and persistent redacted logs plus `runs_index.jsonl` on Drive. |
| **Benchmark Zero-OAuth + Zip Download** | `False` | `True` | `"none"` | No | Full telemetry in `/content/logs/<run_id>`. Run Cell 6 to download a redacted `.zip`. |

## Files written when `ENABLE_ANALYTICS = True`

`SessionLogManager` writes structured, redacted telemetry under `/content/logs/<run_id>/` and guards counters, timings, resource snapshots, and event appends with a lock. When `LOG_STORAGE == "drive"`, it also mirrors every file atomically to `/content/drive/MyDrive/colab-llm/logs/runs/<run_id>/`.

- **`requests_metrics.jsonl`.** One JSON record per inference request with `schema_version: 1`. Fields are `endpoint`, `model`, `stream`, `status_code` (actual upstream HTTP status even when SSE wire status stays `200`), `ttft_ms` on the first `content`, `reasoning_content`, `tool_calls`, `function_call`, or `text` chunk, `total_duration_ms`, `cached_input_tokens`, `prompt_eval_tokens`, `input_tokens_total`, `output_tokens`, `cache_hit_rate_pct`, `prompt_eval_ms`, `eval_ms`, `prompt_eval_tok_s`, `eval_tok_s`, `finish_reason`, `client_disconnected`, and optional redacted `error_preview` capped at 240 characters when `status_code >= 400`.
- **`run_summary.json`.** Session metadata (including `strata_version` captured from the `engine_ready` event for Strata runs), static `hardware` profile with CPU, RAM, GPU, and disk, `resource_snapshots` for `startup`, `after_server_ready`, and `before_stop`, redacted `llama_cmd` for `llama-server` or `strata launch`, per-phase startup timings (`cell0_bootstrap`, `llama_bin` or `strata_bin`, `cloudflared_bin`, `tunnel_prestart`, `model_download`, `model_stage`, `cell3_total`, `server_ready`, `tunnel_auth`, and `cell4_total`), runtime counters (`server_restarts`, `tunnel_restarts`, `proxy_restarts`, `upstream_errors`, `sse_keepalives`, and `client_disconnects`), parsed `llama_metrics` including MTP counters `mtp_accepted_tokens_total`, `mtp_generated_tokens_total`, `mtp_acceptance_rate_avg`, and `mtp_mean_len_avg`, aggregated `request_metrics` with disjoint `requests_aborted` for disconnects and `requests_failed` plus `error_status_counts` for HTTP and upstream errors, and for Strata `engine_metrics`.
- **`runs_index.jsonl`.** Append-only cross-run index written at `startup` and `final` sync when `LOG_STORAGE == "drive"`.
- **`session_events.jsonl`.** Timestamped lifecycle, timing, `engine_ready` with `memlock_limit`, `vision_requested`, `vision_effective`, `runtime_vision`, and Strata `strata_prep_s` and `strata_load_s`, and watchdog `resource_sample` events every 30 seconds.
- **Server log.** `llama-server.log` for `llama.cpp`. For Strata, `strata-launch.log` holds the `strata launch` startup report.
- **Strata's own logs when `ENGINE = "strata"`.** At every sync, the run folder receives redacted copies of Strata's state-folder files prefixed with `strata-`: run config `<name>.json`, setup log, engine log `<name>.engine.log`, and server log `<profile>.server.log`, keeping the last 20 MB of each. `engine_metrics.json` keeps the latest `GET /metrics` reading with engine, totals, recent requests, and hardware. `run_summary.json` stores `engine` and `totals` under `engine_metrics`. Strata's API request monitor stays off and is never read.

Throughput aggregation uses token-weighted averages calculated as `sum(tokens) / sum(ms / 1000)`. It filters out short samples below `MIN_PROMPT_MS = 50.0`, `MIN_EVAL_MS = 50.0`, or `MIN_THROUGHPUT_TOKENS = 2` to prevent skewed tok/s spikes.

## RAM-aware tuning

`compute_autotune_decision()` sets `--cache-ram 0` when effective available RAM is unknown or `< 20.0 GiB`, such as Colab Free T4, and scales `--cache-ram` to `4096`, `8192`, or `16384` MiB on High-RAM runtimes based on residual RAM. PLE page-cache prewarming was removed because `llama-server` already reads PLE tensors eagerly when `lazy_mode == "off"`. See [architecture.md](architecture.md#runtime-auto-tuning-srccolab_llmautotunepy-srccolab_llmserverpy) for exact thresholds.

## Privacy and zero-overhead mode

The notebook does not log or store user prompts, system messages, or model completions. Setting `ENABLE_ANALYTICS = False` disables logging, telemetry parsing, `stream_options.include_usage` injection, Drive log sync, and `.zip` export, and enables the zero-overhead proxy fast path.

## Recommended end-to-end benchmark prompt

To test a served model under sustained generation load without triggering short-sample filtering, run Google AI's Voxel Pagoda prompt from [this post](https://x.com/GoogleAI/status/1951284436739260452):

```text
Design and create a very creative, elaborate, and detailed voxel art scene of a pagoda in a beautiful garden with trees, including some cherry blossoms. Make the scene impressive and varied and use colorful voxels. Use whatever libraries to get this done but make sure I can paste it all into a single HTML file and open it in Chrome.
```

It produces a long, self-contained HTML and JavaScript output that tests sustained token generation and provides a visual check in Chrome.

## Related docs

- [Architecture](architecture.md)
- [Engines and notebook cells](engines.md)
