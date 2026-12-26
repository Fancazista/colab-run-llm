# Complete Strata Terminal CLI Flags (`strata` & `strata launch`)

Auto-extracted from `terminal/strata_cli/launch/cmd.py`, `terminal/strata_cli/cli.py`, and `terminal/data/settings-register.json` (commit `464a7bde8c67caf98a65a971fa8bc9856720941c`).

## `strata launch` Flags (84)

| Flags | Default | Choices / Action | Help |
|---|---|---|---|
| `--preset` | `—` | `NAME` | start a saved preset (other flags change it for this start) |
| `--model` | `—` | `NAME` | the model size, e.g. iq3_xxs, q2_0, ud-q4_k_xl (any case) |
| `--family` | `—` | `NAME` | the model family when a size is offered by several (qwen, swift, coder, ...) |
| `--dsv41-package` | `—` | `FILE` | argparse.SUPPRESS |
| `--model-path` | `—` | `PATH` | use model files you already have: a folder of shards, or one .gguf or .strata file (your own fine-tune, merge or quantization of a model Strata runs) |
| `--custom-label` | `—` | `NAME` | with --model-path: the name your own build is listed under (default: the file's own name). It gets a run config of its own; the official build is never replaced and your files are never copied or deleted |
| `--engine-path` | `—` | `FILE` | hy4-flash: locally built Strata engine (default: build-local-h20/strata or build/strata) |
| `--pack-path` | `—` | `DIR` | hy4-flash: prepared pack (default: pack beside the GGUF); missing packs are prepared locally |
| `--expert-vram` | `—` | `GiB` | hy4-flash: resident GPU expert budget |
| `--resident-experts` | `None` | `argparse.BooleanOptionalAction` | hy4-flash: split trunk experts across GPU and RAM (default: full host preload) |
| `--dfly-model` | `—` | `GGUF` | hy4-flash external DFly2.1 Q8_0 draft GGUF (default ON when present beside model) |
| `--draft-tokens` | `—` | `N` | hy4-flash: DFly2.1 / MTP speculative tokens per verify window (1..7) |
| `--data-dir` | `—` | `DIR` | where downloaded model files are stored (default: Strata's data folder) |
| `--move-data` | `—` | `store_true` | with --data-dir: move the models you already have into the new folder. Without it nothing is moved: your models stay where they are and stay usable, and the new folder gets the new downloads |
| `--context` | `—` | `SIZE` | how much text it remembers at once: 32k, 64k, 128k, 256k or a number of tokens |
| `--kv` | `—` | `FORMAT` | conversation memory format: int8 (default), q4_0 (half the memory), k8v4, fp16 (Inkling-2-Mini: fp16, fp8; CUDA also k8v8, k8v4) |
| `--vision` | `—` | `off|on|gpu|cpu` | let the model read pictures. Default: on when the model can read pictures and the engine has the picture reader. 'on' picks the reader by your graphics memory (NemoChonk: CPU under 40 GB discrete, GPU on 40 GB+ and unified memory; other families: CPU under 24 GB, GPU from 24 GB); gpu / cpu choose one; off turns pictures off |
| `--vision-mode` | `—` | `cpu|gpu` | choose where the picture encoder runs (cpu or gpu; alias for --vision cpu\|gpu so users on 20 GB+ cards can move NemoChonk vision to GPU anytime) |
| `--parallel` | `—` | `N` | requests answered at the same time, 1 to 64 (Inkling-2-Mini runs up to 64; the Qwen engine keeps 16 on NVIDIA and AMD cards and 8 elsewhere; Hy4-Flash answers one; default: fit to your graphics card; one request at a time with the DFlash2 drafter) |
| `--mtp` | `—` | `on|off|auto` | the draft layer that makes answers faster. off starts without it: about 1 GB less graphics memory and less RAM, slower answers; use it when the engine stops at start on a small card or a PC with little RAM. Default: on. Ling-3.2-Air and Qwen4-35B-A3B: its MTP sidecar (a file in the download set that drafts several tokens per step; the answer is the same; MIT licence) is auto by default: the engine decides at start whether it pays (loaded when the whole model is on the card, never in tier C, in tier B only over a fast link); not on a card of 12 GB or less; on forces it, off starts without it. |
| `--drafting` | `—` | `auto|mtp|dflash2|dfly|off` | which drafter guesses words ahead to make answers faster, one at a time: auto (recommended: DFlash2 for Qwen3.8-Flash-Next where the engine has it, else the MTP), mtp, dflash2 (downloads its drafter once, 0.3 to 1.2 GB depending on the model; the size is shown before the download) or off. Hy4-Flash GGUF also accepts dfly with --dfly-model. Auto uses the MTP when several requests run at once; --drafting dflash2 runs with the --parallel count you set. If DFlash2 cannot run (on a model it is not for, for example) the MTP is used alone and the start says why |
| `--draft` | `—` | `on|off` | Inkling-2-Mini only: on asks for the DFlash 2 drafter by name, so the engine loads it even where it would leave it out to keep the whole model on the card (the start then says nothing about it); off starts without it. Same as --set draft=on. The other models ignore it |
| `--draft-vocab` | `—` | `cjk|en|cyrillic|fr|latin` | which tokens the drafter may guess: cjk (the default: with Chinese, Japanese and Korean), en (English and code), cyrillic, fr or latin (each with English and code). Without it Strata picks from this computer's languages |
| `--split-engine` | `—` | `auto|on|off` | NVIDIA, two or more cards: the engine that splits every layer across the cards (faster answers). auto (the default) uses it by itself where it is supported and starts the normal layer split everywhere else; on asks for it and says in one line why it cannot run; off never uses it. Your choice is saved with the preset |
| `--thinking` | `—` | `on|off` | Ling-3.2-Air only (Qwen4-35B-A3B: same as --effort high \| off): whether it thinks before it answers. off (the default for Ling) answers at once; on shows its thinking as reasoning_content first. A request can still ask the other way (enable_thinking or reasoning_effort) |
| `--effort` | `—` | `off|low|high|xhigh` | Qwen4-35B-A3B only: how hard it thinks before it answers. high is the default; low and xhigh think less and more, all show the thinking as reasoning_content; off answers at once. --thinking on means high, --thinking off means off. A request can still ask for another level (reasoning_effort) |
| `--loop` | `—` | `on|off` | "Qwen4-35B-A3B only, Strata's own builds: Loop (2 steps). " + qwen4_family.LOOP_WORDS.replace('%', '%%') |
| `--ple` | `—` | `q4|q8|default|bf16` | Qwen4-35B-A3B only: the PLE n-gram table the model reads beside its weights. Compact / Balanced / Ultra: q4 (11.5 GB) is the default; q8 (21.8 GB) is more exact and is chosen by itself when the RAM holds it. The kquants builds and GSQ-RCO-IQ3_S: default (their own table) or bf16 (full precision, 41 GB more download; kept for later runs). The build (Compact, Balanced, Ultra) is the model name: --model Balanced |
| `--tier` | `—` | `auto|A|B|C` | Ling-3.2-Air only: where its experts live. auto (the default) lets Strata choose from your video memory, RAM and disk; A = all in video memory, B = the hot ones in video memory and the rest in RAM, C = the rest read from the SSD (slow) |
| `--vram-budget-gib` | `—` | `N` | Ling-3.2-Air only: use at most N GiB of the card (default: what is free) |
| `--ram-budget-gib` | `—` | `N` | Ling-3.2-Air only: let the engine hold at most N GiB of RAM (default: the available RAM less 6 GiB) |
| `--turbo-ssd` | `—` | `store_true` | Ling-3.2-Air tier C only: faster, may change answers. The engine skips a cold expert read from the SSD once the experts in memory cover enough of the routing weight. Off unless you ask |
| `--expert-skip` | `—` | `off|medium` | Ling-3.2-Air only: medium = faster, slightly less exact (about 1 word in 60 differs): the engine leaves out an expert that carries little of a token's routing weight. Offered on every Ling engine except the Mac's. Off unless you ask |
| `--cpu-coexec` | `—` | `N` | Ling-3.2-Air only: N CPU threads work on the experts that are not on the card (answers stay identical; off unless you ask) |
| `--speed` | `—` | `WORD` | argparse.SUPPRESS |
| `--full-quality` | `—` | `store_true` | argparse.SUPPRESS |
| `--gpu` | `—` | `LIST` | graphics card numbers to use, e.g. 0 or 0,1 (default: the engine's choice). With more than one card the engine decides which is the Main card; --gpu-roles (instead of --gpu) sets the roles yourself. |
| `--backend` | `—` | `nvidia|amd|intel|auto` | which make of graphics card the engine uses on a PC that has cards of more than one make (default: auto = NVIDIA first, then AMD, then Intel). Your choice is remembered for the next launch, update and app; 'auto' forgets it |
| `--gpu-roles` | `—` | `LIST` | a role for each graphics card: main, helper or off, e.g. 1=main,0=helper (cards you do not name are off). Main does the last steps of every answer; a helper holds part of the model |
| `--tune` | `—` | `quick|thorough|skip` | find the fastest settings first (default: skip) |
| `--tune-allow-small` | `—` | `store_true` | let the tuner also try settings that can change answers very slightly |
| `--dspark` | `—` | `WORD` | argparse.SUPPRESS |
| `--turbo` | `—` | `store_true` | Inkling-2-Mini on NVIDIA or AMD cards: skip the experts that matter least for a word in the last pass (about 3 percent of the expert reads). Faster answers on cards that read the model from RAM or the SSD; answers differ slightly from exact. Off unless you ask. See docs/INKLING_TURBO.md |
| `--turbo-max` | `—` | `store_true` | like --turbo but skips about 16 percent of the expert reads in every pass: faster still, answers differ more (the exact setting is in docs/INKLING_TURBO.md). Off unless you ask |
| `--fast-kernels` | `—` | `store_true` | Inkling-2-Mini on a Radeon AI PRO R9700: run the card's whole fast kernel set (Q8 trunk, fast attention, fast MoE, fast unembed screen, fast DFlash 2). The faster mode: quicker DFlash 2 decode and quicker prompt reading than the default, answers differ slightly from the default (which keeps the 0.2.23 answers and a memory-safe prompt step: 512 tokens at more than four users or when VRAM is short). Off unless you ask. On any other card the engine says so and nothing changes |
| `--deterministic` | `—` | `store_true` | Qwen models on NVIDIA and AMD cards: the same prompt and settings give the same answer on every run. Every expert that is not on the graphics card is computed on the graphics card (a --pcie-frac 1) and the prompt does not use CPU experts (STRATA_PREFILL_CPU_SHARE=0). Decode about 3 percent slower with the model mostly cached, no slower with a small expert cache; prompt speed not measured yet. Off unless you ask (STRATA_DETERMINISTIC=1) |
| `--set` | `[]` | `append` | an advanced engine setting or STRATA_* variable, e.g. prefill=65536 (repeat); unknown names get a warning, not a refusal |
| `--vram-reserve-mib` | `—` | `N` | target MiB of graphics memory to leave free on engines that support a reserve (same as --set vram-reserve-mib=N) |
| `--pool-cores` | `—` | `LIST` | experimental: pin the CPU workers to exactly these logical processors, e.g. 2,4,6,8 or 2-14:2 (the numbers Task Manager or lscpu show). The default is one worker per physical core, which the engine's start line names; two entries on one core are kept with a warning |
| `--access` | `—` | `local|lan|address|cloudflare|tailscale` | local: this computer only; lan: your network; address: one address of this computer (see --listen); cloudflare: a quick tunnel; tailscale: your tailnet |
| `--listen` | `—` | `ADDRESS` | serve on this one address of this computer (a second network card or a VPN) instead of all of them |
| `--port` | `—` | `N` | f'port (default {S.DEFAULT_PORT})' |
| `--api-key` | `—` | `KEY` | the key clients must send (made for you when you share beyond this computer) |
| `--api-key-env` | `—` | `NAME` | read the key from this environment variable |
| `--new-key` | `—` | `store_true` | make a new API key |
| `--no-api-key` | `—` | `store_true` | share beyond this computer without an API key (a warning is shown, nothing is refused) |
| `--save-preset` | `—` | `NAME` | save these choices under this name |
| `--retune` | `—` | `store_true` | with --tune (quick is used when --tune is not given): measure again even when this model was already tuned on this computer (by default a stored tuning result is reused and no measuring is done) |
| `--restart` | `—` | `store_true` | when a model is already serving other choices (or holds the port), stop it and start these. Without it the screens ask once and --no-tui refuses; --yes alone never restarts. The same choices are never restarted: the running address is printed |
| `--no-tui` | `—` | `store_true` | no screens: serve, print the address and return |
| `--open` | `—` | `store_true` | open the server's web page in your browser once it is serving (nothing opens a browser without this) |
| `--yes` | `—` | `store_true` | do not ask questions (for one: whether to download the model on a computer with no engine yet) |
| `--plan` | `—` | `store_true` | show what would happen and exit; nothing is changed |
| `--feed` | `—` | `URL|DIR` | where the signed update feed (engine downloads) is; default: STRATA_UPDATE_FEED or the project's |
| `--output` | `human` | `human|json` | — |
| `--list-presets` | `—` | `store_true` | list saved presets |
| `--delete-preset` | `—` | `NAME` | delete a saved preset |
| `--status` | `—` | `store_true` | show what this command is serving now |
| `--stop` | `—` | `store_true` | stop what this command started (with --preset NAME: that one) |
| `--show-key` | `—` | `store_true` | print the API key of --preset NAME (or of the running launch); with none of those, the key of a model setup.py set up (--model NAME picks one when several have a key) |
| `harness` | `—` | — | opencode, codex, claude-code, cline, omp, pi, hermes, openclaw, deepseek-harness |
| `--url` | `—` | `URL` | the server address (default: the running launch, else http://127.0.0.1:8080) |
| `--key` | `—` | `KEY` | the API key (default: the running launch's) |
| `--key-env` | `—` | `NAME` | read the key from this environment variable |
| `--model` | `—` | `NAME` | the model name the server reports (default: the running launch's) |
| `--context` | `—` | `SIZE` | the context the server was started with (default: the running launch's, else 32k) |
| `--preset` | `—` | `NAME` | take the address, key and model from this saved preset |
| `--check` | `—` | `store_true` | send one prompt and one tool call to the running server the way this app would, and say if each worked |
| `--write` | `—` | `store_true` | write the file(s), after asking; a replaced file is backed up first |
| `--dry-run` | `—` | `store_true` | with --write: preview what would be written or backed up without changing any file on disk |
| `--if-unchanged` | `—` | `store_true` | with --write: a file that already holds exactly the rendered content is left alone - no write, no backup (reported as unchanged) |
| `--yes` | `—` | `store_true` | do not ask before --write |
| `--show-key` | `—` | `store_true` | print the real key instead of a masked one |
| `--output` | `human` | `human|json` | — |

## Launcher Settings Register (`launch_settings`, 72)

| Name | Kind | Family | Default | Status | Notes |
|---|---|---|---|---|---|
| `--thinking on\|off` | launcher-flag | ling-3.2-air | `off` | opt-in | whether Ling-3.2-Air thinks before it answers (reasoning_content); off by default, a request can ask the other way. Goes to the run config key `thinking`, not to the engine |
| `--tier auto\|A\|B\|C` | launcher-flag | ling-3.2-air | `auto` | default | where the experts live: auto lets Strata choose from video memory, RAM and disk (the engine's planner, strata_control/ling32_fit.py); A all in video memory, B card + RAM, C card + RAM + SSD |
| `--vram-budget-gib N` | launcher-flag | ling-3.2-air | `` | opt-in | use at most N GiB of the card for the engine (default: what is free less 600 MiB) |
| `--ram-budget-gib N` | launcher-flag | ling-3.2-air | `` | opt-in | let the engine hold at most N GiB of RAM (default: the available RAM less 6 GiB) |
| `--turbo-ssd` | launcher-flag | ling-3.2-air | `` | opt-in | faster, may change answers: in tier C the engine skips a cold expert read from the SSD once memory covers enough of the routing weight; off unless asked |
| `--cpu-coexec N` | launcher-flag | ling-3.2-air | `` | opt-in | N CPU threads work on the experts that are not on the card; answers stay identical; off unless asked |
| `--expert-skip LEVEL` | launcher-flag | ling-3.2-air | `` | opt-in | Ling-3.2-Air expert skip: medium = the engine's --skip-tau 0.05, faster (about +9 to 10 % on a 3090) and slightly less exact (about 1 word in 60 differs); offered on every Ling engine except the Mac's (measured: +9 to 10 % on a 3090 on Linux in tier B, +9 to 11 % on an RTX 5070 12 GB on Windows in tier C); off unless asked; written into the saved run config as `--skip-tau 0.05` only when on; the desktop app's Ling panel (Models page and the model's settings) has the same choice, Expert skip Off / Medium, and writes the same pair |
| `--expert-skip LEVEL (setup)` | setup-flag | ling-3.2-air | `` | opt-in | Ling-3.2-Air expert skip: medium = the engine's --skip-tau 0.05, faster (about +9 to 10 % on a 3090) and slightly less exact (about 1 word in 60 differs); offered on every Ling engine except the Mac's (measured: +9 to 10 % on a 3090 on Linux in tier B, +9 to 11 % on an RTX 5070 12 GB on Windows in tier C); off unless asked; written into the saved run config as `--skip-tau 0.05` only when on |
| `--tier / --vram-budget-gib / --ram-budget-gib / --turbo-ssd / --cpu-coexec / --thinking` | setup-flag | ling-3.2-air | `` | opt-in | the same options for setup.py (the first install writes them into the run config) |
| `--tier vram\|hybrid\|nvme` | engine-flag | ling-3.2-air | `auto` | default | the engine's own words for tiers A / B / C (strata-ling32 --tier); passed only when the person chose one |
| `--vram-budget-gib / --ram-budget-gib / --turbo-ssd / --cpu-coexec` | engine-flag | ling-3.2-air | `` | opt-in | passed to strata-ling32 only when given |
| `--map-experts` | engine-flag | ling-3.2-air | `` | default | maps the model file in place on a unified-memory PC that holds all of it (DGX Spark, Strix Halo): later starts take seconds |
| `--tc 16 --tc-moe 128 --graph --mla-kernel simt` | engine-flag | ling-3.2-air | `on` | default | the NVIDIA (CUDA) fast path, passed explicitly so a start never depends on an engine default that may move; the engine drops --tc-moe and --graph itself in tiers B and C. AMD and Mac engines get their own sets (the next entries) |
| `STRATA_LING32_SOURCE` | env | ling-3.2-air | `` | opt-in | a base URL that holds the Ling-3.2-Air files (a model held as parts: parts+<base>; the model is not published; nothing is built in) |
| `STRATA_LING32_SHOW` | env | ling-3.2-air | `` | research | 1 lists Ling-3.2-Air in the model list without a source or a file (the tests use it); the release itself is the one word released in data/ling32-sources.json |
| `--vision on/off/gpu/cpu` | launcher-flag | ling-3.2-air | `on` | default | pictures: on by default (the Vision shard Ling-3.2-Air-Vision.strata, 869 MB, is in the download set); off leaves the shard out; gpu / cpu name the picture encoder's device (the engine's --vision-device). A card of 24 GB or more reads on the card (about 1.6 GiB of its memory, freed when idle), a smaller one on the processor (about 1 GiB of RAM) |
| `--vision FILE` | engine-flag | ling-3.2-air | `on` | default | the Vision shard the engine reads pictures with; setup writes it, serve takes it out when the engine does not say images=1 |
| `--vision-device auto/cpu/gpu` | engine-flag | ling-3.2-air | `auto` | opt-in | where the picture encoder runs (auto: the card from 24 GiB of device memory, the processor below); written only when --vision gpu\|cpu is given |
| `--vision-max-pixels N` | engine-flag | ling-3.2-air | `1000000 on a backend that reads pictures on the processor (SYCL, any --vision-device cpu, a card under 24 GiB, an engine that says vision=cpu); off on a GPU encoder (CUDA, HIP, Metal)` | default | big pictures are downscaled to about 1 megapixel (~1000 embeddings) on CPU-encoder backends: the CPU encoder's cost grows with the patches squared (a full-HD photo ~24 s, a 12 MP photo up to ~85 s on an M5 Max; 1 MP ~6 s). Setup writes it for the planned CPU encoder and serve adds it for SYCL and --vision-device cpu (or when the engine's --info --kv line says vision=cpu); a value the person gives wins. The Mac engine encodes on the GPU now (a full-HD photo 2 s instead of 22 s), so the Mac has no cap |
| `--probe-cap` | engine-flag | ling-3.2-air | `on (Windows integrated GPU only)` | default | asked once by setup on a Windows integrated GPU (Strix Halo): the engine allocates 1 GiB pieces until the driver refuses and frees them (a few seconds); the answer, gpu_alloc_cap_gib, is the cap the plan follows (card budget = min(free, cap - 4 GiB), RAM tier = available RAM - 9.5 GiB) |
| `--mtp auto/on/off` | launcher-flag | ling-3.2-air | `auto, except off on a discrete card of 12 GB or less` | default | the MTP sidecar (Ling-3.2-Air-MTP.strata, in the default download set, MIT): the model's own multi-token-prediction layer drafts several tokens per step and the model checks them in one pass, so the answers are the same. auto (the default): the ENGINE decides at start whether the sidecar pays here (`--mtp-auto`): loaded when the whole model is on the card or in one memory pool, never in tier C, and in tier B only over a host-to-device link of 32 GB/s or more (it measures the link); the status line says which it chose. EXCEPT on a discrete card of 12 GB or less, where the file takes room the expert pool needs: off by default there, not downloaded, not counted by the planner. `--mtp on` forces it, `--mtp off` always turns it off |
| `ling32_mtp (run config key)` | launcher-flag | ling-3.2-air | `the sidecar's path when MTP is auto or on` | default | the sidecar's path in the run config; serve makes `--mtp FILE` (forced) or `--mtp-auto FILE` (the engine decides) plus `--spec mtp --spec-adaptive` from it at the start. Not kept in the arguments, because Control reads `--mtp <folder>` as Flash-Next's draft layer |
| `ling32_mtp_mode (run config key)` | launcher-flag | ling-3.2-air | `auto (also when the key is absent)` | default | the word next to the sidecar's path: `auto` (the engine decides at start) or `on` (forced); no path = off |
| `ling32_plan_tier (run config key)` | launcher-flag | ling-3.2-air | `the plan's tier (A, B or C)` | opt-in | the tier the launcher's plan gave: what `auto` does with an engine that cannot decide by itself (no mtp_auto=1 in its --info --kv line): the sidecar only in tier A or on one memory pool |
| `ling32_spec_block (run config key)` | launcher-flag | ling-3.2-air | `4` | opt-in | a ceiling for the adaptive K (the engine's default, the one measured, is 4) |
| `--mtp FILE --spec mtp --spec-adaptive [--spec-block K]` | engine-flag | ling-3.2-air | `on (off on a card of 12 GB or less)` | default | the engine's flags for the sidecar, written by serve at the start only when the file is there and the engine says mtp=1 in `--info FILE --kv`; INFO then says spec=mtp, STAT carries spec_accept, tok_per_verify and spec_k |
| `--mtp-auto FILE --spec mtp --spec-adaptive` | engine-flag | ling-3.2-air | `on (the launcher's default mode is auto)` | default | the engine decides about the sidecar after its memory plan: tier A or one memory pool loads it, tier C never, tier B only over a measured host-to-device link of 32 GB/s or more (`tier store: host-to-device link moved N GB/s`); written by serve only when the engine says mtp_auto=1 in `--info FILE --kv`; the serve INFO line then carries h2d_gbps and spec=off\|mtp |
| `--graph (AMD fast path)` | engine-flag | ling-3.2-air | `on for AMD (HIP) starts` | default | the AMD (HIP, Windows and Linux) engine gets only --graph besides --ctx and --chunk: the NVIDIA-tuned --tc / --tc-moe / --mla-kernel are not repeated, the engine's own choice for AMD is the measured one |
| `--mtp FILE --spec mtp (Mac)` | engine-flag | ling-3.2-air | `on for Mac starts` | default | the Metal engine takes the MTP sidecar like the CUDA and HIP ones since its command line was aligned (L32-METAL f9fbc1d186): --mtp FILE --spec mtp --spec-adaptive, only when its --info FILE --kv says mtp=1; a Mac keeps the whole model in memory: no tiers, no pictures |
| `--effort off\|low\|high\|xhigh` | launcher-flag | qwen4-35b-a3b | `high` | default | how hard Qwen4-35B-A3B thinks before it answers (reasoning_content): high is the model's own default; low and xhigh think less and more, off answers at once. Goes to the run config key `effort` and, through qwen4_family.EFFORT_TEMPLATE_VALUE, to the config's reasoning_effort (the level of requests that name none; a request's own level wins). Not an engine flag |
| `--thinking on\|off` | launcher-flag | qwen4-35b-a3b | `high (on)` | default | for Qwen4-35B-A3B the older on / off word for --effort: on is high, off is off (strata_control/qwen4_family.py effort_of) |
| `--loop on\|off` | launcher-flag | qwen4-35b-a3b | `off` | opt-in | COMING SOON (not in this release: Loop stays off per model source and graphics-card make until the engine support lands, qwen4_family.LOOP_READY). Qwen4-35B-A3B Loop adapter (2 steps): Looped transformer loops over each word twice. Performance will be slower but the quality of response will be higher with much less thinking (the Loop file is strata_dual_coda_loop_v1 with bypass_effort_off: no effect while Effort is Off). Strata's own builds only. On downloads the Loop file (Qwen4-35B-A3B-Loop.safetensors, 147 MB) and counts it in the memory plan; off leaves it out of the download and the plan |
| `--ple q4\|q8` | launcher-flag | qwen4-35b-a3b | `q4, q8 when the RAM holds it` | default | the PLE n-gram table of Qwen4-35B-A3B: Q4 (Qwen4-35B-A3B-PLE-Q4.gguf, 11.5 GB) or Q8_0 (21.8 GB, more exact). Nothing said: the fit rule of strata_control/qwen4_fit.py (Q8_0 only when the RAM also holds it) |
| `--model Compact\|Balanced\|Ultra\|UD-Q4_K_XL` | launcher-flag | qwen4-35b-a3b | `by video memory` | default | the build of Qwen4-35B-A3B: Compact for a 12 to 16 GB card, Balanced for 24 GB, Ultra for 32 GB or more (qwen4_fit.VRAM_BUILDS, one table; a Mac or Spark pool takes the biggest that fits); the fourth build UD-Q4_K_XL is Unsloth's GGUF (community-supported, the same engine, shard 2 holds the PLE table so --ple is not used), listed next to the three and never recommended by the rule |
| `--model GSQ-RCO-IQ2_S\|GSQ-RCO-IQ3_XXS\|GSQ-RCO-IQ3_S` | launcher-flag | qwen4-35b-a3b | `not chosen unless named` | opt-in | ISTA-DASLab's GSQ-RCO GGUFs of Qwen4-35B-A3B (2.75, 3.25 and 3.50 bits per weight; community-supported, the same engine, never recommended by the rule): their own draft layer is the block blk.40 inside the file (no download, 576 MiB on the card), shard 2 is the Q8_0 PLE table; offered on NVIDIA and AMD cards with engine 0.1.76 or newer only, hidden on a Mac and on Intel Arc; the Control's --spec 3 is unchanged (PR #8499 measured 3 best of 2, 3, 4 on one R9700) |
| `--mtp auto/on/off` | launcher-flag | qwen4-35b-a3b | `auto` | default | the MTP sidecar of Qwen4-35B-A3B (Qwen4-35B-A3B-MTP.strata, 375 MB, in the default download set): the model's own multi-token-prediction layer drafts several tokens per step and the model checks them in one pass, so the answers are the same. auto (the default) lets the engine decide at start, on forces it, off leaves it out |
| `--vision on/off/gpu/cpu` | launcher-flag | qwen4-35b-a3b | `on` | default | pictures for Qwen4-35B-A3B: on by default (the Vision shard Qwen4-35B-A3B-Vision.strata, 893 MB, is in the download set); off leaves the shard out. Only on an engine that says images=1 (serve starts without the reader and says so otherwise) |
| `--vision FILE` | engine-flag | qwen4-35b-a3b | `on` | default | the Vision shard of Qwen4-35B-A3B the engine reads pictures with (flag name in qwen4_family.ENGINE_FILE_FLAGS, provisional until Q4-CORE's CORE-API.md); serve takes it out when the engine does not say images=1 |
| `--native FILE --ple-gguf FILE (engine)` | engine-flag | qwen4-35b-a3b | `written by setup` | default | how the engine is handed the Qwen4-35B-A3B model (.strata) and its PLE table (.gguf): one table, qwen4_family.ENGINE_FILE_FLAGS, provisional until Q4-CORE's CORE-API.md |
| `--loop-adapter FILE --loop-passes 2 --loop-coda universal\|compact (engine)` | engine-flag | qwen4-35b-a3b | `off` | opt-in | Per model source and graphics-card make (qwen4_family.LOOP_READY: Strata builds on NVIDIA, AMD and Mac; the Unsloth UD-Q4_K_XL build on NVIDIA and Mac, coming on AMD). The Loop file, 2 passes and the coda (compact only for the Compact build, universal for Balanced, Ultra and UD-Q4_K_XL), never --loop-direct-t1 (the server's own option, made from the config key), made from the run config key `qwen4_loop` at the start (only when Loop is on; off passes nothing) |
| `STRATA_QWEN4_SOURCE` | env | qwen4-35b-a3b | `` | opt-in | a base URL that holds the Qwen4-35B-A3B files (a source set by hand comes first; the shipped list is the public Hugging Face repo and its two ModelScope copies, www.modelscope.ai and www.modelscope.cn, in the order of the Download source setting; `released` is true in data/qwen4-sources.json since 0.2.26) |
| `STRATA_QWEN4_SHOW` | env | qwen4-35b-a3b | `` | research | 1 lists Qwen4-35B-A3B in the model list without a source or a file (the tests and the owner use it); the release itself is the one word released in data/qwen4-sources.json |
| `qwen4_mtp (run config key)` | launcher-flag | qwen4-35b-a3b | `the sidecar's path when MTP is auto or on` | default | the sidecar's path in the run config; serve makes the engine's MTP flags from it at the start (qwen4_family.mtp_engine_args). Not kept in the arguments, because Control reads `--mtp <folder>` as Flash-Next's draft layer |
| `qwen4_mtp_mode (run config key)` | launcher-flag | qwen4-35b-a3b | `auto` | default | the word next to the sidecar's path: auto (also when absent) or on (forced); no path = off |
| `qwen4_loop (run config key)` | launcher-flag | qwen4-35b-a3b | `absent (Loop off)` | opt-in | Counts where qwen4_family.LOOP_READY says so (the Unsloth UD-Q4_K_XL build: NVIDIA and Mac; coming on AMD). The Loop file's path in the run config, present only when Loop is on; serve makes `--loop-adapter FILE --loop-passes 2 --loop-coda C` from it (the UD-Q4_K_XL build also starts without the draft layer while Loop is on; the server bypasses the Loop for Effort Off itself) at the start |
| `effort (run config key)` | launcher-flag | qwen4-35b-a3b | `high` | default | the thinking effort of Qwen4-35B-A3B (off \| low \| high \| xhigh) the launcher writes next to the plain `thinking` switch; serve turns it into the config's reasoning_effort |
| `--effort off\|low\|high\|xhigh (setup)` | setup-flag | qwen4-35b-a3b | `high` | default | setup's thinking effort of Qwen4-35B-A3B: written to the run config key `effort` (and the plain `thinking` switch beside it); the launcher's --effort is the same setting |
| `--loop on\|off (setup)` | setup-flag | qwen4-35b-a3b | `off` | opt-in | Counts where qwen4_family.LOOP_READY says so (the Unsloth UD-Q4_K_XL build: NVIDIA and Mac; coming on AMD). setup's Loop choice for Qwen4-35B-A3B: on fetches Qwen4-35B-A3B-Loop.safetensors (147 MB) and writes the run config key `qwen4_loop` and the engine's loop flags (--loop-adapter, --loop-passes, --loop-coda); off (the default) fetches and writes nothing |
| `--ple q4\|q8 (setup)` | setup-flag | qwen4-35b-a3b | `q4, q8 when the RAM holds it` | default | setup's PLE table choice for Qwen4-35B-A3B (the same setting as the launcher's --ple) |
| `STRATA_QWEN4_ON_MAIN` | env | qwen4-35b-a3b | `` | retired | RETIRED in 0.2.34 (owner 2026-12-16: remove the lite engine). Every Qwen4-35B-A3B .strata tier (Compact / Balanced / Ultra) runs on the main `strata` engine on every backend, AMD too (every card class, one request or several); no package holds strata-q4-lite, so there is nothing for 0 to keep and nothing for 1 to choose. No code reads the variable: the Control dropped qwen4_on_main_forced and the app dropped its switch (qwen4.mjs / qwen4.ts QWEN4_ON_MAIN_SWITCH). A saved run config that still names strata-q4-lite is moved to the main engine once (first Load, `strata models move-to-main`, or `strata update`). Until 0.2.33: on AMD, 1 put a tier on the main engine and 0 kept strata-q4-lite; on NVIDIA, Intel Arc and Mac it changed nothing since 0.2.32. |
| `STRATA_QWEN4_STRP_PROFILE` | env | qwen4-35b-a3b | `on` | rollback | Off switch of the calibrated expert profile (0.2.33): on a CUDA GGUF install setup / `strata update` / Load publishes terminal/data/qwen4_strp_ranks.bin as expert-profile-40x256.bin and migrates an unmodified uniform profile (sha 2d2b771d...) to it (golden top-1 / KL equal or slightly better, decode +4..+30% on a spilling 12 GB card; answers change at noise level). STRATA_QWEN4_STRP_PROFILE=0 (also off / false / no) in the environment those commands run in: no profile is published or migrated (the uniform profile is written when none exists), and an already-published profile is never touched in either direction. SYCL / HIP / Metal are not affected. Python-side only: no engine code reads it. |
| `STRATA_NEMOCHONK_SOURCE` | env | nemochonk | `` | opt-in | a base URL that holds the NemoChonk-Nano-95B-A7B files (the packs at its root, the tokenizer files under tokenizer/); the shipped sources of data/nemochonk-sources.json count only once `released` is true |
| `STRATA_NEMOCHONK_SHOW` | env | nemochonk | `` | research | 1 lists NemoChonk-Nano-95B-A7B in the model list without a source or a file (the tests use it); the release itself is the one word released in data/nemochonk-sources.json |
| `--tier auto/A/B/C` | launcher-flag | nemochonk | `auto` | default | where the experts go: auto lets Strata choose from video memory, RAM and disk (A all on the card, B the hot ones on the card and the rest in RAM, C part read from the SSD). The community engine has no flag for it yet: the choice is the run config's key nemochonk_tier and the words of the plan (nemochonk_fit.ENGINE_FLAGS["tier"]) |
| `--effort off/low/high/xhigh` | launcher-flag | nemochonk | `high` | default | how much it thinks: low / high / max (xhigh) are the model card's levels, off leaves the [MODEL_SETTINGS] block out; written as the run config's reasoning_effort, a request can still ask the other way |
| `--kv bf16/q8_0/q4_0` | launcher-flag | nemochonk | `bf16` | default | the attention memory format for the legacy PR #10138 engine's --kv; ncx (.strata packs) plans BF16 KV itself (1280 bytes a token and layer across the 8 sparse-attention layers) and does not take --kv |
| `--vision on/off` | launcher-flag | nemochonk | `on` | default | pictures: on by default (the Vision shard NemoChonk-Nano-95B-A7B-Vision.strata, 1.62 GiB, is in the download set; cpu under 40 GB discrete, gpu on 40 GB+ and unified memory, or --vision gpu\|cpu / --vision-mode gpu\|cpu); off leaves the shard out and omits --vision / --vision-mode; not supported on a Mac yet |
| `--mtp on/off (DMTP5)` | launcher-flag | nemochonk | `on on verified Fast Partial-MTP classes (0.35 GiB VRAM) and Apple Silicon Mac; off elsewhere` | default | the DMTP5 drafter shard (1.00 GiB, NemoChonk-Nano-95B-A7B-DMTP5.strata): Fast Partial-MTP (0.35 GiB) is on by default on bw_big, bw_small (16 GB+), ada (24 GB+), ampere (24 GB+), volta (16 GB+), rdna4, rdna3 (20 GB+), rdna35 Strix Halo, sycl Arc Pro B70, gb10 DGX Spark, and Apple Silicon Mac (--spec-pack); refused on unsupported cards; explicit --mtp on\|off or --drafting mtp\|off always wins |
| `--mtp-dir FILE` | engine-flag | nemochonk | `` | default | PR #10138 engine (legacy safetensors/GGUF): the file that supplies the MTP head; not emitted for ncx .strata packs (which use --dmtp5) |
| `--mmproj FILE` | engine-flag | nemochonk | `` | default | PR #10138 engine (legacy safetensors/GGUF): the picture reader; not emitted for ncx .strata packs (which use --vision / --vision-mode) |
| `--elastic 1` | engine-flag | nemochonk | `auto in CUDA ncx (<=24.5 GiB or ctx > 128K)` | default | PR #10138 engine (legacy safetensors/GGUF): CUDA VMM elastic KV/expert borrowing; CUDA ncx auto-enables elastic KV + VMM shrinkable PoolArena on <=24.5 GiB cards or ctx > 128K without needing this CLI flag |
| `--ctx N` | engine-flag | nemochonk | `131072` | default | the context in tokens (4K to 1M); the model's own contexts are the list of nemochonk_family.CONTEXTS |
| `--dmtp5 FILE` | engine-flag | nemochonk | `on on verified Fast Partial-MTP classes (0.35 GiB); off elsewhere` | default | ncx/ncsy (the runtime of our .strata packs): the DMTP5 drafter shard (0.35 GiB Fast Partial-MTP); written by default on verified winning classes (bw_big, bw_small 16 GB+, ada 24 GB+, ampere 24 GB+, volta 16 GB+, rdna4, rdna3 20 GB+, rdna35, sycl B70, gb10) when the shard is on disk |
| `--vision FILE --vision-mode cpu/gpu` | engine-flag | nemochonk | `cpu under 40 GB discrete, gpu on 40 GB+ and unified memory` | default | ncx/ncsy: the Vision shard and where its encoder runs (discrete cards <40 GB default to cpu to save ~2 GiB VRAM for hot experts; `--vision gpu\|cpu`, `--vision-mode gpu\|cpu`, config `nemochonk_vision_device`/`vision_device`, or STRATA_NEMOCHONK_VISION_DEVICE wins); written only when the shard is on the disk |
| `--peer-device N` | engine-flag | nemochonk | `` | default | ncx (CUDA only): emitted only when two discrete CUDA cards hold 100 % of the routed experts in VRAM (tier A; peer EP-2 has no pool); otherwise runs single-GPU pool+RAM on the lead card |
| `STRATA_GLIMMER_SOURCE` | env | glimmer | `` | opt-in | base URL override for Meta Muse-Glimmer 1.5 GGUF target and companion files; shipped sources in data/glimmer-sources.json apply once released is true |
| `STRATA_GLIMMER_SHOW` | env | glimmer | `` | research | 1 lists Muse-Glimmer 1.5 in catalogs before data/glimmer-sources.json flips released to true |
| `--ctx N` | engine-flag | glimmer | `131072` | default | context length in tokens (4096..1048576) for strata-glimmer |
| `--parallel N` | engine-flag | glimmer | `1` | default | continuous batching slots (1..64) for strata-glimmer |
| `--kv auto/fp16/q8_0/q5_0/q4_1/nvfp4/q4_0` | engine-flag | glimmer | `auto` | default | global attention KV cache format for strata-glimmer (auto selects per VRAM and GPU architecture) |
| `--draft FILE` | engine-flag | glimmer | `on when usable VRAM >= 12 GiB (GSQ-RCO-2.5 on 12 GB)` | default | DFlash-2 speculative drafter GGUF sidecar for strata-glimmer |
| `--mmproj FILE --vision-mode auto/cpu/gpu` | engine-flag | glimmer | `cpu under 23.5 GiB discrete, gpu on >= 23.5 GiB or UMA` | default | ViT-G/14 vision projector GGUF and encoder placement for strata-glimmer |

## Top-Level `strata` CLI Flags (`cli.py`, 265)

| Flags | Default | Choices / Action | Help |
|---|---|---|---|
| `--version` | `—` | `_VersionAction` | print the version and the interpreter this terminal runs on |
| `--profile`, `--config` | `—` | `CONFIG.json` | — |
| `--engine` | `strata` | `strata|mock` | strata: the engine in the run config (default); mock: a scripted engine for client tests, no GPU and no model |
| `--host` | `—` | — | — |
| `--port` | `—` | — | — |
| `--parallel` | `—` | — | requested concurrent engine slots |
| `--batch-groups` | `—` | — | requested pipeline groups (auto or positive integer) |
| `--max-queue` | `—` | — | maximum pending inference calls beyond effective slots |
| `--queue-timeout` | `—` | — | seconds to wait for the first engine turn (0.1..600) |
| `--batch-telemetry` | `None` | `argparse.BooleanOptionalAction` | sample actual engine decode-window rows for the monitor (opt-in) |
| `--offline` | `—` | `store_true` | disable remote image fetches and MCP/tool subprocesses |
| `--ready-file` | `—` | — | absolute path for a new instance record (use a private directory) |
| `--shutdown-timeout` | `30` | — | seconds to drain owned inference calls on stop (0..300) |
| `--plan` | `—` | `store_true` | validate and print the effective launch without starting |
| `--output` | `human` | `human|json|jsonl` | human output, JSON plan, or JSONL foreground lifecycle |
| `--json` | `—` | `store_true` | alias for --plan --output json |
| `--quiet` | `—` | `store_true` | suppress human informational output |
| `name` | `—` | — | — |
| `--from-config` | `—` | `CONFIG.json` | — |
| `--output` | `human` | `human|json` | — |
| `--output` | `human` | `human|json` | — |
| `name` | `—` | — | — |
| `--effective` | `—` | `store_true` | — |
| `--output` | `human` | `human|json` | — |
| `name` | `—` | — | — |
| `--output` | `human` | `human|json` | — |
| `name` | `—` | — | — |
| `assignments` | `—` | — | — |
| `--plan` | `—` | `store_true` | show changes without saving |
| `--output` | `human` | `human|json` | — |
| `name` | `—` | — | — |
| `--from-config` | `—` | `CONFIG.json` | — |
| `--plan` | `—` | `store_true` | show the source change without saving |
| `--if-revision` | `—` | `REVISION` | fail if the saved profile changed since preview |
| `--output` | `human` | `human|json` | — |
| `name` | `—` | — | — |
| `--output` | `human` | `human|json` | — |
| `name` | `—` | — | — |
| `--output` | `human` | `human|json` | — |
| `name` | `—` | — | — |
| `--to` | `—` | `REVISION` | — |
| `--output` | `human` | `human|json` | — |
| `--output` | `human` | `human|json` | — |
| `--profile` | `—` | — | saved profile name or run config JSON path |
| `--components` | `—` | `store_true` | include component inventory (default) |
| `--live` | `—` | `store_true` | query host GPUs and compare selected device indices |
| `--output` | `human` | `human|json` | — |
| `--profile` | `—` | — | — |
| `--live` | `—` | `store_true` | query host GPUs and compare selected device indices |
| `--output` | `human` | `human|json` | — |
| `manifest` | `—` | — | path to the component manifest (JSON) |
| `--backend` | `None` | — | the backend family to check the component against |
| `--target` | `None` | — | override the platform key, for checking another machine's manifest on this one |
| `--output` | `human` | `human|json` | — |
| `--output` | `human` | `human|json` | — |
| `--backend` | `None` | — | ask for one backend family instead of detecting it |
| `--components-dir` | `None` | — | the component folder (default: STRATA_COMPONENTS_DIR or the per-user folder) |
| `--full` | `—` | `store_true` | hash every file, not only the entrypoint |
| `--output` | `human` | `human|json` | — |
| `--installed` | `—` | `store_true` | limit discovery to local setup run configs |
| `--served` | `—` | `store_true` | inspect the currently served model |
| `--install-dir` | `—` | — | absolute path to a Strata installation |
| `--url` | `—` | — | Strata server root; remote connections require HTTPS |
| `--connection` | `—` | — | saved read-only connection |
| `--credential-env` | `—` | — | environment variable containing the server credential |
| `--timeout` | `—` | — | bounded request timeout in seconds |
| `--output` | `human` | `human|json` | — |
| `model_id` | `—` | — | — |
| `--install-dir` | `—` | — | absolute path to a Strata installation |
| `--output` | `human` | `human|json` | — |
| `name` | `—` | `NAME` | a model size (IQ3_S, iq3_s) or family/size (qwen/IQ3_S) |
| `--family` | `—` | — | the model family, when the size alone is not enough |
| `--data-dir` | `—` | — | look in this data folder instead of the one strata launch uses |
| `--output` | `human` | `human|json` | — |
| `path` | `—` | `PATH` | — |
| `--plan` | `—` | `store_true` | inspect only; adoption requires a qualified model workflow |
| `--output` | `human` | `human|json` | — |
| `model_id` | `—` | — | the build's id, as `strata models list` shows it |
| `--install-dir` | `—` | — | absolute path to a Strata installation |
| `--yes` | `—` | `store_true` | do it; without it nothing is removed and the command only says what would be |
| `--output` | `human` | `human|json` | — |
| `model_id` | `—` | — | the model's id, as `strata models list` shows it |
| `--install-dir` | `—` | — | absolute path to a Strata installation |
| `--yes` | `—` | `store_true` | do it; without it nothing is removed and the command only says what would be |
| `--output` | `human` | `human|json` | — |
| `to` | `—` | `NEW_FOLDER` | not needed with --resume, --leave or --status |
| `--resume` | `—` | `store_true` | finish a move that was interrupted |
| `--leave` | `—` | `store_true` | give up an interrupted move: keep the old folder and remove the partial copies |
| `--status` | `—` | `store_true` | say whether a move was interrupted (changes nothing) |
| `--from` | `—` | `OLD_FOLDER` | the folder the models are in now (default: the data folder in use) |
| `--install-dir` | `—` | — | absolute path to a Strata installation whose run configs should follow the files |
| `--plan` | `—` | `store_true` | say what would happen and change nothing |
| `--cancel-file` | `—` | `PATH` | stop (safely) when this file appears |
| `--output` | `human` | `human|json|jsonl` | — |
| `--profile` | `—` | — | — |
| `--plan` | `—` | `store_true` | read-only calibration preflight |
| `--measure` | `—` | `store_true` | run decode sweep and save a report |
| `--review-result` | `—` | `REPORT.json` | show a candidate and its freshness |
| `--apply-result` | `—` | `REPORT.json` | smoke-test and apply a fresh report |
| `--review-rollback` | `—` | `REPORT.json` | check whether an applied result can be restored |
| `--rollback-result` | `—` | `REPORT.json` | smoke-test and restore the configuration before an application |
| `--out` | `—` | `REPORT.json` | new report path for --measure |
| `--exclusive` | `—` | `store_true` | assert all model instances using these devices are stopped |
| `--output` | `human` | `human|json` | — |
| `--update` | `—` | `store_true` | update an existing install (what START-HERE.bat --update / ./setup.sh --update run) instead of setting one up |
| `setup_args` | `—` | — | options passed to setup.py, e.g. --family qwen --model Q2_0 --yes |
| `--profile` | `—` | — | — |
| `--die-with-pid` | `—` | `PID` | stop the instance (drained) when this process ends; for an app that owns it |
| `--plan` | `—` | `store_true` | — |
| `--wait` | `300` | — | — |
| `--shutdown-timeout` | `30` | — | — |
| `--output` | `human` | `human|json` | — |
| `--profile` | `—` | — | — |
| `--output` | `human` | `human|json` | — |
| `--profile` | `—` | — | — |
| `--wait` | `300` | — | — |
| `--load` | `—` | `store_true` | load an unloaded model for the generation check |
| `--plan` | `—` | `store_true` | preview the owned instance and verification effect |
| `--if-owner-id` | `—` | `OWNER_ID` | require the owner shown by verify --plan |
| `--if-instance-id` | `—` | `INSTANCE_ID` | require the instance shown by verify --plan |
| `--output` | `human` | `human|json` | — |
| `--profile` | `—` | — | — |
| `--plan` | `—` | `store_true` | review the current owner and instance |
| `--wait` | `330` | — | — |
| `--if-owner-id` | `—` | — | require the owner ID from --plan |
| `--if-instance-id` | `—` | — | require the instance ID from --plan |
| `--output` | `human` | `human|json` | — |
| `--profile` | `—` | — | only this profile's leftovers |
| `--output` | `human` | `human|json` | — |
| `--profile` | `—` | — | — |
| `--plan` | `—` | `store_true` | compare current and saved launch without draining |
| `--allow-source-switch` | `—` | `store_true` | permit a new source config file when the old file remains available for rollback |
| `--allow-source-migration` | `—` | `store_true` | permit edited run config bytes using a private rollback snapshot |
| `--wait` | `1000` | — | — |
| `--startup-wait` | `300` | — | — |
| `--if-profile-revision` | `—` | `REVISION` | — |
| `--if-owner-id` | `—` | `OWNER_ID` | require the owner ID shown in --plan |
| `--if-instance-id` | `—` | `INSTANCE_ID` | require the instance ID shown in --plan |
| `--if-source-sha256` | `—` | `SHA256` | require the candidate source bytes shown in --plan |
| `--output` | `human` | `human|json` | — |
| `operation_id` | `—` | — | — |
| `name` | `—` | — | — |
| `--profile` | `—` | — | — |
| `--output` | `human` | `human|json` | — |
| `--limit` | `20` | — | — |
| `--kind` | `—` | `runtime.restart|engine.calibrate.measure|components.verify` | — |
| `assignment` | `—` | `KEY=VALUE` | — |
| `--plan` | `—` | `store_true` | — |
| `--to` | `—` | `REVISION` | — |
| `--exclusive` | `—` | `store_true` | assert exclusive device access for a calibration measurement |
| `--if-revision` | `—` | `REVISION` | fail if the saved recipe changed since preview |
| `--if-profile-revision` | `—` | `REVISION` | fail if the saved serving profile changed since preview |
| `--if-owner-id` | `—` | `OWNER_ID` | require the runtime owner shown in a restart recipe plan |
| `--if-instance-id` | `—` | `INSTANCE_ID` | require the runtime instance shown in a restart recipe plan |
| `--if-source-sha256` | `—` | `SHA256` | require the candidate run-config bytes shown in a restart recipe plan |
| `--profile` | `—` | — | saved serving profile or installed run config |
| `--url` | `—` | — | server root; remote connections require HTTPS |
| `--suite` | `standard-v1` | `standard-v1|serving-smoke|parallel-mixed-v1|parallel-overload-v1|parallel-cancel-v1|parallel-prefill-cancel-v1` | standard-v1 (default) follows docs/BENCHMARK_PROTOCOL.md; the others are serving suites for your own comparisons |
| `--concurrency` | `None` | — | serving suites: simultaneous requests (1..16, or 1..64 for parallel-overload-v1; default 4) |
| `--repeat` | `None` | — | serving suites: repeat measured phases (1..5; default 1) |
| `--condition` | `—` | — | serving suites: operator label for this run, e.g. baseline or monitor-default |
| `--require-managed-match` | `—` | `store_true` | serving suites: require the local owner host and current profile to match the serving instance |
| `--request-timeout` | `None` | — | serving suites: seconds per request (1..600; default 120). The standard suite fixes it at 1800 |
| `--out` | `—` | `NEW_DIRECTORY` | new output directory (required for serving suites). Standard suite: a new folder <date>-standard-<gpu>-<run id> under ./bench/results or ./bench-results |
| `--credential-env` | `STRATA_API_KEY` | — | — |
| `--telemetry-credential-env` | `None` | — | — |
| `--output` | `human` | `human|json` | — |
| `--optional-concurrency` | `—` | `store_true` | also run the optional stage: four short requests released together, three rounds |
| `--no-start` | `—` | `store_true` | with --profile: never start the engine; use only a server that is already running |
| `--load-timeout` | `1800` | `SECONDS` | with --profile: how long to wait for the engine to load the model (default 1800) |
| `--track` | `custom` | `default|custom` | default: an unmodified release's setup-generated settings; custom (the default here): anything else |
| `--track-notes` | `None` | `TEXT` | the release and setup choices (default track) or the changes made (custom track) |
| `--model-revision` | `—` | `REV` | immutable revision of the quantization repository |
| `--source-revision` | `—` | `REV` | revision of the original Qwen/Qwen3.8-Flash-Next weights |
| `--tokenizer-revision` | `—` | `REV` | — |
| `--quantization` | `—` | `NAME` | when it cannot be read from the model file names |
| `--custom-pack` | `—` | `TEXT` | describe a prepared pack or custom expert profile |
| `--background` | `—` | `append` | a program that ran during the benchmark (repeatable) |
| `--build-options` | `—` | `LIST` | comma-separated build options of a source build |
| `--skip-model-hash` | `—` | `store_true` | do not hash the model files (the run is then marked nonconforming) |
| `--profile` | `—` | — | saved serving profile |
| `--path` | `—` | — | absolute run directory or results.json |
| `--output` | `human` | `human|json` | — |
| `path` | `—` | — | — |
| `--output` | `human` | `human|json|markdown` | — |
| `--out` | `—` | `NEW_FILE` | write Markdown to a new file |
| `baseline` | `—` | — | — |
| `candidate` | `—` | — | — |
| `--output` | `human` | `human|json|markdown` | — |
| `--out` | `—` | `NEW_FILE` | write Markdown to a new file |
| `--workspace` | `—` | — | the directory holding the work (and, optionally, .strata/checks.json) |
| `--prompt` | `—` | — | what the revision should achieve |
| `--attempts` | `2` | — | bounded revision attempts (0 = checkpoint and check the baseline only); the specification's default is two |
| `--revise-command` | `None` | — | the command that performs ONE revision attempt. It runs with the candidate directory as its working directory, receives the prompt in STRATA_TIMESKIP_PROMPT and the attempt number in STRATA_TIMESKIP_ATTEMPT, and must not touch the workspace. Without it no revision is attempted, which yields an inconclusive run rather than a fabricated improvement. |
| `--state-dir` | `None` | — | where runs are recorded (default: $STRATA_TIMESKIP_DIR or $XDG_STATE_HOME/strata/time-skip, %%LOCALAPPDATA%%\Strata\time-skip on Windows) |
| `--output` | `human` | `human|json` | — |
| `run_id` | `—` | — | — |
| `--state-dir` | `None` | — | — |
| `--output` | `human` | `human|json` | — |
| `--state-dir` | `None` | — | — |
| `--output` | `human` | `human|json` | — |
| `run_id` | `—` | — | — |
| `--workspace` | `None` | — | destination (default: the workspace the run recorded) |
| `--attempt` | `None` | — | apply this revision attempt (chosen by the person after review) instead of the retained checkpoint |
| `--dry-run` | `—` | `store_true` | report what would change without writing anything |
| `--restore` | `—` | `store_true` | put the original back instead of applying the result |
| `--state-dir` | `None` | — | — |
| `--output` | `human` | `human|json` | — |
| `--engine` | `—` | — | the engine binary to interrogate and measure |
| `--backend` | `—` | `list(BACKENDS)` | the backend family the engine package claims |
| `--model` | `—` | — | the model identifier the measurements belong to |
| `--objective` | `generation` | `generation|prefill|latency` | — |
| `--trials` | `16` | — | the bounded short sweep (default 16) |
| `--time` | `1800.0` | — | displayed total-time bound in seconds |
| `--repeats` | `3` | — | paired repeats per candidate (default 3, the specification's floor) |
| `--hold` | `[]` | `append` | hold a dimension constant instead of searching it (repeatable) |
| `--output` | `human` | `human|json` | — |
| `--engine` | `—` | — | the engine binary to measure |
| `--backend` | `—` | `list(BACKENDS)` | — |
| `--model` | `—` | — | the model the measurements belong to |
| `--objective` | `generation` | `generation|prefill|latency` | — |
| `--trials` | `16` | — | bounded number of candidate configurations (default 16) |
| `--time` | `1800.0` | — | displayed total-time bound in seconds |
| `--repeats` | `3` | — | paired repeats per candidate (default 3, the specification's floor) |
| `--prompt-tokens` | `512` | — | the workload's prompt length; fixed for the whole sweep |
| `--max-new` | `128` | — | the workload's output length; fixed for the whole sweep |
| `--mode` | `protocol` | `protocol|api` | protocol measures the engine's own serve protocol (cheap, for every candidate); api drives the real HTTP API the agent uses (the confirmation, and the only mode that reflects a user's wait) |
| `--api-prompt` | `In one short sentence, what is a hash table?` | — | the prompt the api mode sends |
| `--api-expect` | `None` | — | a regular expression the answer must match for the run to count as correct; without it correctness is not checked |
| `--api-port` | `8123` | — | — |
| `--config` | `None` | — | the run configuration the api mode starts the worker with |
| `--boot-timeout` | `600.0` | — | how long one candidate may take to become ready |
| `--request-timeout` | `600.0` | — | how long one measured request may take |
| `--model-path` | `None` | — | the model's file, so the sweep's identity is a content digest rather than a name. Without it the record is incomparable to everything, which is safer than being falsely comparable. |
| `--context` | `None` | — | the context the measurements were taken at |
| `--full-digests` | `—` | `store_true` | hash the model and engine completely instead of sampling; slower but the strongest identity |
| `--hold` | `[]` | `append` | hold a dimension constant instead of searching it (repeatable) |
| `--state-dir` | `None` | — | — |
| `--output` | `human` | `human|json` | — |
| `job_id` | `—` | — | the completed sweep whose recommendation to apply |
| `--config` | `None` | — | the run configuration to change (strata-<model>.json) |
| `--model-path` | `None` | — | the model file, to re-check the identity before writing |
| `--context` | `None` | — | — |
| `--state-dir` | `None` | — | — |
| `--output` | `human` | `human|json` | — |
| `application_id` | `—` | — | — |
| `--state-dir` | `None` | — | — |
| `--output` | `human` | `human|json` | — |
| `job_id` | `—` | — | — |
| `--state-dir` | `None` | — | — |
| `--output` | `human` | `human|json` | — |
| `--state-dir` | `None` | — | — |
| `--output` | `human` | `human|json` | — |
| `--workspace` | `—` | — | — |
| `--resume` | `—` | — | — |
| `--quiet` | `—` | `store_true` | suppress human informational output |
| `--prompt-file` | `—` | — | — |
| `--policy` | `—` | — | — |
| `--output` | `jsonl` | `jsonl` | — |
| `--quiet` | `argparse.SUPPRESS` | `store_true` | suppress human informational output |
| `action` | `—` | `list` | — |
| `--output` | `human` | `human|json` | — |
| `--shell` | `bash` | `bash|zsh|fish` | which shell to print the script for (default bash) |
| `--json` | `—` | `store_true` | alias for --output json |
| `--quiet` | `argparse.SUPPRESS` | `store_true` | suppress human informational output |
