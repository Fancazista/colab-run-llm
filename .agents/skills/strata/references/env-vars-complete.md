# Complete Strata Engine Environment Variables (`STRATA_*`)

Auto-extracted from `terminal/data/settings-register.json` (commit `464a7bde8c67caf98a65a971fa8bc9856720941c`).
Lists all **1399** active engine switches (`default`, `opt-in`, `rollback`; excludes internal `research`/`retired` debug traces).
Pass via shell environment (`STRATA_KVA=1`) or `strata launch --set NAME=value`.

| Env Var | Type | Default | Status | Backends | Docs | Note |
|---|---|---|---|---|---|---|
| `STRATA_A770_GR16` | int | `—` | opt-in | sycl | — | Added via consolidated community Qwen4 PR stack. |
| `STRATA_A770_Q4K` | flag | `—` | opt-in | sycl | — | Added via consolidated community Qwen4 PR stack. |
| `STRATA_A770_Q6_U16` | int | `—` | rollback | sycl | — | Added via consolidated community Qwen4 PR stack. |
| `STRATA_AD102_B6_EXTRA` | flag | `—` | opt-in | cuda-hip | — | Opt-in AD102 sm_89 extra B6 MMVQ variant (PR #9747). |
| `STRATA_AD102_GDN_COMMIT` | flag | `—` | opt-in | cuda, cuda-hip | — | Opt-in batched GDN state commit across slots (PR #9748). |
| `STRATA_AD102_GRAPH_GUARD` | flag | `—` | opt-in | cuda-hip | — | Opt-in AD102 graph capture guard. |
| `STRATA_AD102_IQ_DOWN512` | flag | `—` | opt-in | cuda-hip | — | Opt-in AD102 IQ3_S 512-thread down-projection tuning (PR #9747). |
| `STRATA_AD102_IQ_FIXED` | flag | `—` | opt-in | cuda-hip | — | Opt-in AD102 fixed IQ3_S dispatch tuning (PR #9747). |
| `STRATA_AD102_IQ_GU512` | flag | `—` | opt-in | cuda-hip | — | Opt-in AD102 IQ3_S 512-thread gate/up tuning (PR #9747). |
| `STRATA_AD102_OPT` | flag | `—` | default | cuda-hip | — | Default-on on AD102 sm_89 via nv_defaults: B6 MMVQ optimization (PR #9747). |
| `STRATA_AD102_QSA` | flag | `—` | default | cuda-hip | — | Default-on on AD102 sm_89 via nv_defaults: fused QSA gate+quantize & segmented top-k (PR #9747). |
| `STRATA_AD102_RESIDENT_SLAB` | flag | `—` | opt-in | cuda-hip | — | Opt-in AD102 resident slab allocator tuning. |
| `STRATA_AD102_SHARED_HEAD` | flag | `—` | opt-in | cuda-hip | — | Opt-in DFlash2 shared-head multi-slot batching for batch=3 spec=6 (PR #9748). |
| `STRATA_AD102_TRUNK` | flag | `—` | opt-in | cuda-hip | — | Opt-in DFlash2 joint-block trunk batching (PR #9748). |
| `STRATA_ADAPT_ASYNC_WAIT` | int | `1` | default | cuda-hip | — | [auto] tunable with a built-in default 1 (src/program/generate.cpp:13300) |
| `STRATA_ADAPT_CALLBACK_WARMUP` | flag | `—` | default | cuda-hip | DETAILS.md:1263, DETAILS.md:1796, README.md:46 | [auto] on unless set to 0 (src/program/generate.cpp:7749) |
| `STRATA_ADAPT_FETCH` | int | `0` | default | cuda-hip | DETAILS.md:1315, README.md:67, README.md:82 | =2 is the default of a compute capability 12.x CUDA card with 16 GiB of memory or less (RTX 5050 to 5080 and laptop parts), decided by th... |
| `STRATA_ADAPT_FETCH_DMA` | int | `—` | opt-in | cuda-hip | — | Added via consolidated community Qwen4 PR stack. |
| `STRATA_ADAPT_FETCH_MARGIN` | float | `—` | default | cuda-hip | DETAILS.md:1315 | [auto] described as on by default (code) |
| `STRATA_ADAPT_FETCH_MIN` | float | `—` | opt-in | cuda-hip | DETAILS.md:1315 | [auto] documented for users (docs/DETAILS.md:1076) |
| `STRATA_ADAPT_JOB_CPU` | int | `—` | default | cuda-hip, sycl | DETAILS.md:1536 | [reviewed] Pinning is on by default; the variable only picks a CPU or disables pinning (-1). [src comment: spare SMT sibling pinned by de... |
| `STRATA_ADAPT_LAG` | int | `1` | default | cuda-hip, sycl | DETAILS.md:1313, DETAILS.md:1314, DETAILS.md:1579 | [auto] on by default for some GPU architectures only (sm_86 src/core/nv_defaults.cpp:32=2; sm_60 src/core/nv_defaults.cpp:46=2); opt-in e... |
| `STRATA_ADAPT_MID` | flag | `—` | default | cuda-hip | DETAILS.md:147 | [reviewed] the #4870 mid-coverage adaptive tier (every 2, 192 swaps, decay 0.92 at 15-65% of the experts in VRAM) was on by default in 0.... |
| `STRATA_ADAPT_NOWAIT` | flag | `—` | default | cuda-hip, sycl | DETAILS.md:1313, DETAILS.md:1579, DETAILS.md:1581 | [auto] on by default for some GPU architectures only (sm_86 src/core/nv_defaults.cpp:31=1; sm_60 src/core/nv_defaults.cpp:45=1); opt-in e... |
| `STRATA_ADAPT_OVERLAP` | string | `—` | opt-in | cuda-hip | AMD_HIP.md:659, DETAILS.md:1313, DETAILS.md:1315 | [reviewed] "adaptive swap copies overlap the next window"; measured gain, engine turns it off on layer splits. [checklist-143.md:9] |
| `STRATA_ADAPT_PICK_INLINE` | int | `1` | default | cuda-hip | — | [auto] tunable with a built-in default 1 (src/program/generate.cpp:13299) |
| `STRATA_ADAPT_PROMPT_WARM` | flag | `—` | rollback | cuda-hip | — | Default ON (0 disables): warms adaptive expert cache hotness scores from prompt routing histogram so hot experts promote during/after pre... |
| `STRATA_ADAPT_SIGNAL` | flag | `—` | rollback | cuda-hip | DETAILS.md:1264 | [reviewed] "STRATA_ADAPT_SIGNAL=host brings the callback back"; v0.1.43.1 stream-order copy is the new default. [release-v0.1.43.1.md:10] |
| `STRATA_ADAPT_ZERO_STALL` | flag | `—` | rollback | cuda-hip, sycl | — | Default ON (0 disables): zero-stall async background hot-expert promotion via dedicated copy stream + non-blocking completion poll across... |
| `STRATA_AMD_COMMUNITY_TUNING` | flag | `—` | opt-in | cuda-hip | AMD_HIP.md:892, AMD_HIP.md:895, AMD_HIP.md:912 | [auto] documented for users (docs/AMD_HIP.md:687), 2 more |
| `STRATA_ARENA_COPY_REGISTER` | flag | `—` | opt-in | sycl | INTEL.md:712 | Opt-in (=1), off by default: register host expert arena chunks with Level Zero during expert cache fill (engine/sycl/src/core/expert_cach... |
| `STRATA_ARENA_FALLBACK_RESIDENT` | flag | `—` | opt-in | cuda-hip | DETAILS.md:941 | [auto] documented for users (docs/DETAILS.md:765) |
| `STRATA_ARENA_FILE_CACHE` | flag | `—` | default | cuda-hip | DETAILS.md:920 | #5327: set to 0 to refuse an arena shortfall that free pages, droppable file cache or a reserved hugetlb pool could serve (the 0.1.56 beh... |
| `STRATA_ARENA_MMAP` | flag | `—` | opt-in | cuda-hip, hip, sycl | DETAILS.md:289, DETAILS.md:1788, README.md:52 | [reviewed] Writes experts.bin for mmap experts; user-facing storage option, off unless set. [gh-sweep-1028/WORKLIST-ENGINE.md:101] |
| `STRATA_ARENA_PIN_GIB` | flag | `—` | opt-in | cuda-hip, hip, sycl | AMD_HIP.md:539, BATCHING.md:415, DETAILS.md:297 | [auto] documented for users (docs/AMD_HIP.md:477), 8 more |
| `STRATA_ARENA_RAM_WAIT_S` | float | `20.0` | opt-in | cuda-hip | DETAILS.md:919 | [auto] documented for users (docs/DETAILS.md:743) |
| `STRATA_ARGMAX_MULTI` | int | `—` | opt-in | cuda-hip, sycl | DETAILS.md:1743 | [auto] documented for users (docs/DETAILS.md:1434) |
| `STRATA_ARGMAX_ROWS_SM70` | int | `—` | opt-in | cuda-hip | DETAILS.md:1580, NVIDIA_V100.md:57, NVIDIA_V100.md:75 | [auto] documented for users (docs/NVIDIA_V100.md:63), 1 more |
| `STRATA_ATTN_BATCH` | int | `32` | default | sycl | — | [auto] tunable with a built-in default 32 (sycl/src/prefill/prefill.cpp:717) |
| `STRATA_ATTN_DAILY` | flag | `—` | default | cuda-hip | DETAILS.md:1348, DETAILS.md:1579, DETAILS.md:1582 | [auto] on by default for some GPU architectures only (sm_86 src/core/nv_defaults.cpp:35=1); opt-in elsewhere; the variable overrides it |
| `STRATA_ATTN_LANECELL` | flag | `-1` | default | cuda-hip, sycl | COMMUNITY_BENCHMARKS.md:51, RADEON_780M.md:86, STRIX_HALO.md:115 | [auto] on by default for some GPU architectures only (gfx12 src/core/arch_defaults.cpp:51=1; gfx1151 src/core/arch_defaults.cpp:81=1); op... |
| `STRATA_ATTN_MERGE_ACTIVE` | string | `—` | default | sycl | INTEL.md:681, INTEL.md:708 | On by default on Battlemage via bm_default_on (PR #4185, docs/INTEL.md), off on Alchemist; =0 disables active-chunk merge in batched QSA ... |
| `STRATA_ATTN_MERGE_V2` | int | `-1` | default | cuda-hip | — | [auto] on by default for some GPU architectures only (gfx12 src/core/arch_defaults.cpp:52=1); opt-in elsewhere; the variable overrides it |
| `STRATA_ATTN_PERCELL` | flag | `—` | default | sycl | — | [auto] on unless set to 0 (sycl/src/prefill/prefill.cpp:3560) |
| `STRATA_ATTN_PF` | int | `—` | default | cuda-hip | — | Default-on on Ampere sm_86 via nv_defaults: decode attention prefetch. |
| `STRATA_ATTN_PRE75` | flag | `—` | opt-in | cuda-hip, sycl | NVIDIA_V100.md:42, OLDER_GPUS.md:37, OLDER_GPUS.md:143 | [auto] documented for users (docs/NVIDIA_V100.md:42), 2 more |
| `STRATA_ATTN_PRE75_SLOTS` | int | `—` | opt-in | cuda-hip | — | PR #6548: multi-slot pre-sm_75 QSA decode attention batching |
| `STRATA_ATTN_RS` | int | `2` | opt-in | sycl | INTEL.md:542, INTEL.md:642, INTEL.md:643 | [auto] documented for users (docs/INTEL.md:398), 2 more |
| `STRATA_ATTN_SM60_HFMA2` | flag | `—` | opt-in | cuda | — | Opt-in Pascal sm_60 HFMA2 FlashDecoding decode attention (PR #9951). |
| `STRATA_ATTN_SM60_HYBRID` | flag | `—` | opt-in | cuda | — | Opt-in Pascal sm_60 HFMA2 hybrid KV decode attention (PR #9951). |
| `STRATA_ATTN_V3` | flag | `—` | rollback | cuda-hip | DETAILS.md:1418 | [auto] described as on by default (code); rollback wording at code; name first appears in v0.1.45 |
| `STRATA_AUX_CPUS` | flag | `—` | opt-in | cuda-hip, sycl | DETAILS.md:1532, INTEL.md:713 | [auto] documented for users (docs/DETAILS.md:1253) |
| `STRATA_AUX_STAGER` | int | `—` | opt-in | cuda-hip, sycl | DETAILS.md:1537, INTEL.md:713, README.md:341 | [auto] documented for users (docs/DETAILS.md:1258) |
| `STRATA_B6_MMVQ_ROWS` | int | `0` | default | cuda-hip | DETAILS.md:1352, DETAILS.md:1579, DETAILS.md:1580 | [auto] on by default for some GPU architectures only (sm_86 src/core/nv_defaults.cpp:39=1; sm_60 src/core/nv_defaults.cpp:49=1); opt-in e... |
| `STRATA_B70_SPEC_CAP` | int | `—` | opt-in | sycl | — | Override Intel Arc Pro B70 speculative window cap (default 8, clamped to kVerifyMaxT). |
| `STRATA_B70_VHEAD_Q6` | flag | `—` | opt-in | sycl | — | Opt-in bitplane vocab head acceleration for Q6_K output heads on Intel Arc Pro B70 (=1). |
| `STRATA_BATCH_ASYNC_COMMIT` | flag | `—` | opt-in | cuda-hip | DETAILS.md:1632 | Asynchronous batch commit (commit_slot_prefixes_async) behind the next drafting: 1 on, 0 off; never on Metal. Unset: off (0.1.75.1) unles... |
| `STRATA_BATCH_ATTN_ROWS` | int | `—` | default | cuda-hip, sycl | BATCHING.md:753, BATCHING.md:762 | the engine's own default (the parallel-request stack, bit-exact, QUAL-PAR): on with 2 or more batch slots on Linux CUDA (arch_defaults.cp... |
| `STRATA_BATCH_DECODE_SHARE` | float | `0.5` | opt-in | cuda-hip, sycl | BATCHING.md:212, BATCHING.md:291, BATCHING.md:386 | [auto] documented for users (docs/BATCHING.md:176), 5 more |
| `STRATA_BATCH_DF2_CONF` | float | `0.35` | default | cuda-hip | — | [auto] tunable with a built-in default 0.35 (src/program/generate.cpp:14211) |
| `STRATA_BATCH_DF2_FUSED` | flag | `—` | rollback | cuda-hip | — | Batched multi-slot DFlash2 drafting (#10035); default on, =0 reverts to per-slot launch. |
| `STRATA_BATCH_DF2_FUSED_GRAPH` | flag | `—` | opt-in | cuda-hip | — | Opt-in CUDA graph capture for batched multi-slot DFlash2 (#10035). |
| `STRATA_BATCH_DF2_MAXX` | int | `99` | default | cuda-hip | — | [auto] tunable with a built-in default 99 (src/program/generate.cpp:14212) |
| `STRATA_BATCH_FIXED_GRAPH` | int | `—` | opt-in | cuda-hip | — | Minimum active slots for guarded fixed-layout batch graphs; requires STRATA_BATCH_SELF_COMMIT. Idle slot safety checks can fall back to t... |
| `STRATA_BATCH_GDN_GROUPS` | int | `—` | default | cuda-hip, sycl | BATCHING.md:754, BATCHING.md:762 | the engine's own default (the parallel-request stack, bit-exact, QUAL-PAR): on with 2 or more batch slots on Linux CUDA (arch_defaults.cp... |
| `STRATA_BATCH_GROUPS_AUTO` | int | `—` | rollback | sycl | — | [reviewed] Two B-series cards with 8+ slots run 2 pipelined groups by default since 0.2.9; variable turns it off. [rel029/BODY-FINAL.md:28] |
| `STRATA_BATCH_GROUPS_NV_SERIAL` | string | `—` | rollback | cuda-hip | BATCHING.md:117, BATCHING.md:518, BATCHING.md:520 | [reviewed] Pipelined batch groups became default in 0.2.7; this restores the old one-group serial mode. [docs/release-notes-0.2.7.md:21] |
| `STRATA_BATCH_ITL_MIN_CHUNK` | int | `—` | opt-in | cuda-hip | BATCHING.md:217 | Opt-in consolidated PR #9141 switch (STRATA_BATCH_ITL_MIN_CHUNK) |
| `STRATA_BATCH_ITL_TARGET_MS` | float | `0.0` | opt-in | cuda-hip | BATCHING.md:215 | Opt-in consolidated PR #9141 switch (STRATA_BATCH_ITL_TARGET_MS) |
| `STRATA_BATCH_MTP` | flag | `—` | opt-in | cuda-hip, sycl | BATCHING.md:48, INTEL.md:735 | [auto] documented for users (docs/BATCHING.md:25) |
| `STRATA_BATCH_MTP_ATTN_SLOTS` | int | `0` | opt-in | cuda-hip | — | PR #6547: batched MTP multi-slot attention dispatch |
| `STRATA_BATCH_MTP_FUSED` | flag | `—` | opt-in | cuda-hip | — | PR #6547: fused multi-slot batched MTP drafting |
| `STRATA_BATCH_MTP_SERIAL` | flag | `—` | rollback | cuda-hip | BATCHING.md:64, BATCHING.md:117 | [reviewed] "split+batch default pipelined groups win ... (BATCH_MTP_SERIAL=1 old)"; restores old serial groups. [checklist-1431.md:44] |
| `STRATA_BATCH_MTP_WIDE` | flag | `—` | opt-in | cuda-hip | — | Opt-in with STRATA_WINDOW_MAX_T=16: use wide serial batch-MTP or DFlash2 windows on one device; per-slot native MTP drafts remain narrow. |
| `STRATA_BATCH_PLE_OVERLAP` | flag | `—` | opt-in | cuda-hip | — | Overlap eligible single-stage batch PLE gathers with layer 0. |
| `STRATA_BATCH_QSA_ATTN` | flag | `—` | opt-in | sycl | INTEL.md:706 | Opt-in (=1), off by default: batched multi-query QSA decode attention across verify-window rows (engine/sycl/src/kernels/cuda/qsa_decode_... |
| `STRATA_BATCH_QSA_STREAM_OPT` | string | `0` | opt-in | cuda-hip | — | PR #6548: streamed-KV QSA slot-group batching optimization |
| `STRATA_BATCH_SELF_COMMIT` | flag | `—` | default | cuda, cuda-hip | BATCHING.md:147, BATCHING.md:556, BATCHING.md:644 | the engine's own default (the parallel-request stack, bit-exact, QUAL-PAR): on with 2 or more batch slots on Linux CUDA (arch_defaults.cp... |
| `STRATA_BATCH_SIDE_MIXER` | flag | `—` | opt-in | cuda-hip | — | PR #6548: batched side-mixer dispatch across active slots |
| `STRATA_BATCH_SNAP` | flag | `—` | default | cuda-hip | — | [reviewed] Snap batch slot draft rows to canonical ladder {1,4,8,16,24,32} in wide fused speculative mode to bound graph count; set =0 to... |
| `STRATA_BATCH_SUFFIX` | flag | `—` | default | cuda-hip | — | [reviewed] Enable per-slot SuffixDrafter in wide DFlash2 batch mode; set =0 to disable. [engine/src/program/generate.cpp:17411] |
| `STRATA_BATCH_WIDE_DF2` | flag | `—` | opt-in | cuda-hip | DETAILS.md:1632 | DFlash2 batch windows wider than 8 rows (up to kVerifyMaxT) on wide builds: 1 on, 0 = 8 rows. Unset: off (0.1.75.1) unless, for the engin... |
| `STRATA_BATCH_YIELD_CHUNKS` | int | `—` | opt-in | cuda-hip | BATCHING.md:398, QWEN4_35B.md:204 | [auto] documented for users (docs/BATCHING.md:336) |
| `STRATA_BF16_TC` | int | `-1` | default | cuda-hip, sycl | DETAILS.md:1422, NVIDIA_V100.md:41, OLDER_GPUS.md:28 | [reviewed] "=1 / =0 turns it on / off on any 7.x card"; on by default for 7.x. [src/prefill/gemm.cu:790] |
| `STRATA_BF16_TC_KS` | flag | `—` | default | cuda-hip | — | [reviewed] Blackwell sm_120 (desktop) DSM-cluster split-K (KS=4/8, 0 static BSS, deterministic reduction) for wide-64 BF16 TC GEMMs (n_to... |
| `STRATA_BMG_GGUF_DEV_I8` | flag | `—` | rollback | sycl | — | Rollback switch (=0) for Battlemage device-side INT8 XMX GGUF MoE prefill kernel (default on). |
| `STRATA_BMG_GGUF_FUSED_GU` | flag | `—` | rollback | sycl | INTEL.md:509 | Set to 0 to disable fused gate/up, SwiGLU and hidden quantization for resident Qwen4 GGUF INT8 prefill. |
| `STRATA_BMG_GGUF_KQ_PANELS` | flag | `—` | rollback | sycl | INTEL.md:510 | Set to 0 to use the original oneMKL path for resident Qwen4 GGUF Q2_K and Q3_K expert panels. |
| `STRATA_BMG_MMVF_SG16` | flag | `—` | rollback | sycl | — | Rollback switch (=0) for Battlemage SG16 matrix-vector kernel across Qwen4 dense shapes (default on). |
| `STRATA_BW_DEEP_SPEC` | flag | `—` | rollback | cuda-hip | — | Rollback switch (=0) for Blackwell (>=22 GiB, cc 12.0) adaptive DFlash2+LOOK deep speculation up to T=17 (default on). |
| `STRATA_BW_DF2_CHAIN` | flag | `—` | opt-in | cuda, cuda-hip | — | Opt-in (=1) second-block DFlash2 chaining inside Blackwell adaptive deep speculation. |
| `STRATA_BW_Q4` | flag | `—` | opt-in | cuda-hip | DETAILS.md:1637 | strata-q4-lite: the NVIDIA speed path master switch (STRATA_NV_Q4 is its alias). Needs -DQ4LITE_BW_Q4=ON at build time (CMake default OFF... |
| `STRATA_BW_Q4_DF2` | string | `—` | rollback | cuda-hip | — | [reviewed] Emergency off switch (STRATA_BW_Q4_DF2=0) to force Q4Dflash2::load to fall back to MTP or plain decode in strata-q4-lite. |
| `STRATA_BW_Q4_DF2_CHAIN_THRESH` | float | `—` | opt-in | cuda-hip | — | [reviewed] Cumulative Block-1 selector confidence threshold to trigger chained DFlash2 Block-2 drafting in q4lite (default 0.45). |
| `STRATA_BW_Q4_DF2_EXACT_HEAD` | string | `—` | opt-in | cuda-hip | — | [reviewed] Force exact S8_K lm_head evaluation for DFlash2 drafting in q4lite instead of fast bit-plane top-16 scan. |
| `STRATA_BW_Q4_EXACT` | flag | `—` | opt-in | cuda-hip | — | Lossless bit-exact mode under STRATA_BW_Q4=1: guarantees 100% bit-identical greedy output vs off while keeping lossless Blackwell speedup... |
| `STRATA_BW_Q4_WIN_NS` | flag | `—` | opt-in | cuda-hip | — | [reviewed] Override Ozaki/INT8-TC slice count (1..3) for q4lite verify-window GEMM (defaults to 3 in EXACT mode, 1 in FAST mode). |
| `STRATA_CACHE_DIR` | flag | `—` | opt-in | sycl | INTEL_INT8_EXPERTS.md:22 | [reviewed] Directory for the crossover cache file; user-set path, no experiment verdict. [phaseA-tests/gh-sweep-1028/WORKLIST-ENGINE.md:67] |
| `STRATA_CACHE_MESSAGE_BOUNDARY` | int | `—` | opt-in | cuda-hip, sycl | MESSAGE_BOUNDARY_CACHE.md:15, PROMPT_CACHE_TAIL.md:40 | [auto] documented for users (docs/MESSAGE_BOUNDARY_CACHE.md:15), 1 more |
| `STRATA_CACHE_PIN_FRAC` | flag | `—` | default | cuda-hip | — | default 0.25 on low-VRAM cards (engine/include/strata/core/low_vram_rules.hpp:105, engine/src/program/generate.cpp:14825); 0 disables cac... |
| `STRATA_CHUNKED_FILL` | flag | `—` | opt-in | sycl | — | SYCL header environment switch scanned from engine/sycl/include. |
| `STRATA_CKPT_ASYNC` | flag | `—` | opt-in | cuda, cuda-hip | DETAILS.md:1912, DETAILS.md:1918, DETAILS.md:1919 | [auto] documented for users (docs/DETAILS.md:1598), 3 more |
| `STRATA_CKPT_POOL` | flag | `—` | default | cuda-hip | BATCHING.md:143, BATCHING.md:144, DETAILS.md:1921 | on by default (lane PARK-POOL): in a single-stage serve with a conversation cache the checkpoint pool is on and keeps ready checkpoints (... |
| `STRATA_CKPT_POOL_READY` | int | `-1` | default | cuda-hip | DETAILS.md:1921 | unset: the engine picks the count (lane PARK-POOL): as many ready checkpoints as fit in a twelfth of the conversation cache, at most 4 (p... |
| `STRATA_CKPT_REREAD` | flag | `—` | opt-in | cuda, cuda-hip, sycl | KVA.md:92, PROMPT_CACHE_TAIL.md:39 | [auto] documented for users (docs/KVA.md:92), 1 more |
| `STRATA_CKPT_THREADS` | flag | `—` | opt-in | cuda-hip | BATCHING.md:144 | [auto] documented for users (docs/BATCHING.md:119) |
| `STRATA_CKPT_VRAM_SLOTS` | int | `0` | opt-in | cuda-hip | DETAILS.md:1919 | [auto] documented for users (docs/DETAILS.md:1605) |
| `STRATA_COALESCE_COLD_DF2` | string | `—` | opt-in | cuda-hip | — | Added via consolidated community Qwen4 PR stack. |
| `STRATA_COLD_OVERLAP` | int | `0` | opt-in | cuda-hip | DETAILS.md:318, release-notes-0.2.0.md:60 | [auto] documented for users (docs/DETAILS.md:290), 1 more |
| `STRATA_COLD_TRACE` | flag | `—` | opt-in | cuda-hip | AMD_HIP.md:470 | [auto] documented for users (docs/AMD_HIP.md:408) |
| `STRATA_COMMIT_BATCH` | flag | `—` | default | cuda-hip, sycl | — | [auto] on unless set to 0 (src/core/verify.cpp:2944) |
| `STRATA_COMMIT_SYNC` | flag | `—` | default | cuda-hip, sycl | — | [auto] on unless set to 0 (src/core/verify.cpp:3874) |
| `STRATA_CONVERT_THREADS` | int | `0` | rollback | cuda-hip | — | threads of the load-time model conversion (default: the machine's threads, up to 8); 1 = the old single-threaded loop; the bytes do not d... |
| `STRATA_COPY_ENGINE` | flag | `—` | opt-in | sycl | INTEL.md:283, INTEL.md:531 | [auto] documented for users (docs/INTEL.md:204), 1 more |
| `STRATA_COPY_HIP_PRIO` | int | `—` | opt-in | cuda-hip | — | [reviewed] Review states the dma copy priority switch stays opt-in. [phaseA-tests/review-144.md:350] |
| `STRATA_CPU_EXPERTS` | flag | `—` | default | cuda-hip, sycl | — | Universal concurrent CPU-miss MoE pool control (auto \| 0 \| N): dormant when 100% resident; dynamically activates with PCIe H2D self-cal... |
| `STRATA_CPU_GOVERNOR` | flag | `—` | opt-in | cpu, cuda-hip, sycl | — | Low-priority CPU pool and sleeping stager governor (#9087) |
| `STRATA_CPU_IQ_ALL_EXACT1` | flag | `—` | default | cpu | DETAILS.md:1324, DETAILS.md:1579, DETAILS.md:1580 | [auto] on by default for some GPU architectures only (sm_86 src/core/nv_defaults.cpp:33=1); opt-in elsewhere; the variable overrides it |
| `STRATA_CPU_YMM` | flag | `—` | default | cpu | — | [auto] on unless set to 0 (src/kernels/cpu/expert.cpp:152) |
| `STRATA_CPU_ZEN5` | int | `—` | rollback | cpu | — | Forces cpu_zen5_desktop(), the CPU check of the CPU expert-row defaults measured on a Zen 5 desktop only (Ryzen 9 9950X); the output is b... |
| `STRATA_CUDA_PEER_P2P` | int | `—` | opt-in | cuda-hip | — | force direct cudaMemcpyPeerAsync transport on dual-GPU Inkling CUDA EP2 regardless of latency probe |
| `STRATA_CUDA_PEER_PINNED` | int | `—` | opt-in | cuda-hip | — | force portable pinned-host bounce buffer transport instead of direct P2P on dual-GPU Inkling CUDA EP2 |
| `STRATA_CUDA_ROUTER_OLD` | flag | `—` | rollback | cuda-hip | — | Set to 1 to restore the portable CUDA router_top10 kernel instead of router_top10_fast_kernel. |
| `STRATA_CUDA_STACK_BYTES` | flag | `—` | opt-in | cuda | — | Opt-in consolidated PR #9141 switch (STRATA_CUDA_STACK_BYTES) |
| `STRATA_CVEC_FUSE` | flag | `—` | default | cuda-hip, sycl | RADEON_780M.md:84, STRIX_HALO.md:113 | [auto] on by default for some GPU architectures only (gfx12 src/core/arch_defaults.cpp:47=1; gfx1151 src/core/arch_defaults.cpp:73=1); op... |
| `STRATA_DBG_GDN` | flag | `—` | opt-in | cuda-hip, sycl | BATCHING.md:616 | [auto] documented for users (docs/BATCHING.md:554) |
| `STRATA_DEFAULTS` | string | `—` | rollback | cuda-hip | AMD_HIP.md:608, BATCHING.md:518, BATCHING.md:520 | [auto] described as on by default (docs/MMVQ_IL_TABLE.md:18); rollback wording at docs/release-notes-0.2.7.md:33; first named in release ... |
| `STRATA_DENSE_F32` | int | `—` | opt-in | cuda | COMMUNITY_BENCHMARKS.md:112, OLDER_GPUS.md:26, OLDER_GPUS.md:140 | [auto] documented for users (docs/COMMUNITY_BENCHMARKS.md:65), 6 more |
| `STRATA_DENSE_GEMM_ESIMD` | flag | `—` | rollback | sycl | — | [reviewed] Battlemage (SG16) builds: on by default (ESIMD dense GEMM, 2D block loads, no SLM, ~70 TFLOP/s on the B70); =0 takes the packe... |
| `STRATA_DENSE_GEMM_PK` | flag | `—` | rollback | sycl | — | [reviewed] Battlemage (SG16) builds: =0 turns off the packed-B BM=128 dense GEMM kernel and uses the first own kernel (same bits). [engin... |
| `STRATA_DENSE_I8_TC` | int | `0` | opt-in | cuda-hip | — | code_default=0 in engine/src/kernels/cuda/dense_i8_tc.cu:1246; opt-in INT8 tensor-core dense GEMM override |
| `STRATA_DENSE_I8_TC_CPASYNC` | int | `—` | default | cuda-hip | — | Double-buffered cp.async + PDL Q8_0 INT8 Tensor Core dense decode kernel for T=1..64 on sm_80+ (default 2=PDL on desktop sm_120 excl. sm_... |
| `STRATA_DENSE_I8_TC_FUSE` | flag | `—` | opt-in | cuda-hip | — | Fuse multi-output Q8_0 INT8 TC projections (GDN QKV+Z, QSA Q+K+V) via dense_i8_tc_q8_multi_mmvq for T<=8 on sm_80+ when STRATA_DENSE_I8_T... |
| `STRATA_DENSE_I8_TC_K512` | flag | `—` | opt-in | cuda-hip | — | 512-col double-buffered cp.async.cg Q8_0 INT8 TC decode kernel for T<=8, n_in%512==0 on sm_80+ when STRATA_DENSE_I8_TC_MIN_T<=8 and nv821... |
| `STRATA_DENSE_I8_TC_L2ACT` | flag | `—` | opt-in | cuda-hip | — | Opt-in L2-cached activation dense Q8_0 INT8 TC kernel for T=33..64 on sm_80+ W64 builds: 0 off (default), auto (L2 >= 32 MiB), or 1 (force). |
| `STRATA_DENSE_I8_TC_MIN_T` | int | `9` | default | cuda, cuda-hip | — | code_default=9 in engine/src/kernels/cuda/native_mmvq.cu:3769; minimum token batch threshold for INT8 TC dense GEMM |
| `STRATA_DENSE_I8_TC_Q8_ONLY` | int | `—` | opt-in | cuda-hip | — | Opt-in guard for STRATA_DENSE_I8_TC (0=off default, 1=on): restricts dense_i8_tc_mmvq at T<=8 to Q8_0 (type 8) and large Q6_K outputs (n_... |
| `STRATA_DENSE_MMQ` | flag | `—` | opt-in | cuda-hip, hip, sycl | AMD_HIP.md:299, DETAILS.md:1339, prefill-ab.md:24 | [auto] documented for users (docs/AMD_HIP.md:272), 1 more |
| `STRATA_DENSE_XMX` | flag | `—` | opt-in | sycl | — | [reviewed] oneMKL builds: =1 runs the engine's own XMX dense prompt GEMM instead of oneMKL (A/B runs); the Windows build has no oneMKL an... |
| `STRATA_DEQUANT_SIDE` | flag | `—` | opt-in | cuda-hip | DETAILS.md:1952 | [reviewed] Side-stream dequant option from PR 3779; falls back safely; no retire verdict. [phaseA-tests/gh027/gates/3779-sm80-checklist.m... |
| `STRATA_DEQUANT_WIDE` | int | `-1` | rollback | cuda-hip | DETAILS.md:1360, DETAILS.md:1361, DETAILS.md:1588 | [reviewed] "on by default for sm_80 (off: STRATA_DEQUANT_WIDE=0)"; bitwise identical, shipped 0.2.7. [gh027/bodies/3712.md:1] |
| `STRATA_DETERMINISTIC` | flag | `—` | opt-in | cuda-hip | DETERMINISTIC.md:13 | Repeatable answers (--deterministic; Terminal: strata launch --deterministic). Every expert that is not on the GPU is computed on the GPU... |
| `STRATA_DF2_ATTN_MODE` | string | `—` | default | cuda-hip, metal, sycl | — | Selects causal or noncausal visibility within the DFlash2 draft block. The q4_lite geometry defaults to causal; other geometries default ... |
| `STRATA_DF2_ATTN_SPLIT` | flag | `—` | opt-in | cuda-hip | — | opt-in CUDA sm_80+ DFlash2 BF16 attention split-K (65-chunk loop-free 32-key kernel for kv_heads<=4, 33-chunk for kv_heads>4) with cooper... |
| `STRATA_DF2_ATTN_TC` | flag | `—` | rollback | cuda-hip | — | default on in engine/src/kernels/cuda/dflash2.cu:1705; =0 rolls back DFlash2 tensor-core attention to scalar path |
| `STRATA_DF2_BATCH_AUTO` | flag | `—` | opt-in | cuda-hip | — | Opt-in consolidated PR #9141 switch (STRATA_DF2_BATCH_AUTO) |
| `STRATA_DF2_BF16_RING` | flag | `—` | rollback | cuda-hip, hip | — | default on in engine/src/kernels/cuda/dflash2.cu:1705; =0 rolls back DFlash2 tensor-core attention to scalar path |
| `STRATA_DF2_CTX_BATCH` | flag | `—` | rollback | cuda-hip | — | default on in engine/src/core/dflash2.cpp:1049; =0 disables DFlash2 batched context projection |
| `STRATA_DF2_END_UPDATE` | flag | `—` | default | cuda-hip | — | [auto] on unless set to 0 (src/program/generate.cpp:19269) |
| `STRATA_DF2_FUSE_H` | flag | `—` | default | metal | — | [auto] on unless set to 0 (metal/src/engine/dflash2.inc:408) |
| `STRATA_DF2_GEMM` | int | `1` | default | cuda-hip | — | DFlash2 Q8 GEMM variant selector: unset/1 = auto table by row count (sm_120 table gated on STRATA_SM120_PERF and not STRATA_DEFAULTS=026)... |
| `STRATA_DF2_GEMM_TC` | flag | `—` | opt-in | cuda-hip | — | opt-in DFlash2 tensor-core GEMM path in engine/src/kernels/cuda/dflash2.cu:1838 |
| `STRATA_DF2_HEAD_IL` | flag | `—` | default | cuda-hip | — | [auto] on unless set to 0 (src/core/dflash2.cpp:524) |
| `STRATA_DF2_KV_BF16` | flag | `—` | rollback | sycl | — | Added via consolidated community Qwen4 PR stack. |
| `STRATA_DF2_KV_FUSE` | flag | `—` | opt-in | cuda-hip | — | opt-in CUDA sm_80+ DFlash2 all-layer 2-launch fused INT8 TC record_kv (0-ULP bitwise identical to per-layer TC record_kv) and L-1 selecto... |
| `STRATA_DF2_MAX_ACTIVE_SLOTS` | string | `—` | opt-in | cuda-hip | — | Opt-in consolidated PR #9141 switch (STRATA_DF2_MAX_ACTIVE_SLOTS) |
| `STRATA_DF2_OVERLAP_CTX` | flag | `—` | opt-in | cuda-hip | — | opt-in CUDA DFlash2 speculative context update overlapped beside target lm_head via external taps-ready event on solo decode (0-ULP bitwi... |
| `STRATA_DF2_SHADOW_SKIP` | int | `—` | default | cuda-hip | — | [reviewed] Match-length threshold (default 8, 0 off, >0 json+diff shadow source>=3, <0 json-only source==3) to defer DFlash2 draft on Sha... |
| `STRATA_DF2_SHORTLIST` | flag | `—` | opt-in | cuda-hip, metal | — | Metal DFlash2 top-K vocabulary shortlist size override (default 0 = full vocab; >0 restricts draft LM-head to top-K shortlist). |
| `STRATA_DF2_SHORTLIST_BASE` | int | `16384` | opt-in | cuda-hip | — | Override DFlash2 vocabulary shortlist size base (default auto-tuned per arch). |
| `STRATA_DF2_SM120_GEMM` | flag | `—` | opt-in | cuda-hip | — | opt-in CUDA sm_120 DFlash2 DP4A GEMM dispatch table (Q4_0 v31/v40/v41, Q8_0 v24/v15; 0-ULP bitwise identical to default table, sm_86 unto... |
| `STRATA_DFLASH_WMMA` | flag | `—` | default | hip | — | enabled by default on gfx1151 Windows via engine/src/core/arch_defaults.cpp:211 (read in engine/src/kernels/cuda/dflash2.cu:544) |
| `STRATA_DF_PDL` | int | `0` | default | cuda-hip | DGX_SPARK_LINUX.md:125 | [reviewed] "Keep (owner rule: bit-exact gains are kept)"; sm_90+ only, kept off elsewhere unmeasured. [blackwell/decisions/E21.md:14] |
| `STRATA_DF_PLE` | int | `0` | default | cuda-hip | — | [reviewed] On by default on sm_120 with CUDA 13.0+ (bit-exact windowed PLE post-ops + history snapshot); set =0 to roll back. [engine/src... |
| `STRATA_DISJOINT_ADAPT` | int | `—` | opt-in | cuda-hip, sycl | DISJOINT_EXPERT_CACHE.md:15, README.md:40 | [auto] documented for users (docs/DISJOINT_EXPERT_CACHE.md:15) |
| `STRATA_DMA_BATCH` | int | `—` | opt-in | cuda-hip, sycl | BATCHED_DMA.md:3, BATCHED_DMA.md:9, DETAILS.md:1313 | [reviewed] Documented "--pcie-mode dma, STRATA_DMA_BATCH=1" user option. [docs/BATCHED_DMA.md:3] |
| `STRATA_DOORBELL_PLAIN` | flag | `—` | opt-in | sycl | — | SYCL header environment switch scanned from engine/sycl/include. |
| `STRATA_DOT_X4` | string | `—` | rollback | cpu | — | The 4-row dot kernels are the CPU default from two tokens per expert call; =0 restores the 0.2.22 form (#7075). |
| `STRATA_DOWN_WS` | flag | `—` | opt-in | cuda-hip | OLDER_GPUS.md:170, release-notes-0.2.7.md:53 | [auto] documented for users (docs/OLDER_GPUS.md:169), 1 more |
| `STRATA_DQ_FAST` | flag | `—` | default | cuda-hip | — | Default-on via nv_defaults: fast Q6_K/IQ4_XS dequant to FP16/BF16 (PR #9532). |
| `STRATA_DUMP_FIRST_LOGITS` | flag | `—` | opt-in | cuda-hip, sycl | DGX_SPARK_LINUX.md:132 | [auto] documented for users (docs/DGX_SPARK_LINUX.md:131) |
| `STRATA_DUMP_MOE_INPUT` | string | `—` | opt-in | cuda-hip | NVFP4.md:116, NVFP4.md:188 | [auto] documented for users (docs/NVFP4.md:113), 1 more |
| `STRATA_EMBED_VRAM` | flag | `—` | opt-in | cuda-hip | DETAILS.md:1952 | [auto] documented for users (docs/DETAILS.md:1638) |
| `STRATA_EP_MIRROR` | flag | `—` | opt-in | sycl | INTEL.md:732, INTEL.md:734 | Opt-in (=1), off by default: mirror peer-owned experts in pinned RAM on card 0 under --expert-parallel-device (engine/sycl/src/program/ge... |
| `STRATA_EP_PREFILL` | int | `—` | rollback | sycl | INTEL.md:732 | On by default under --expert-parallel-device (#3273, docs/INTEL.md): card N computes its resident experts during prompt chunks; STRATA_EP... |
| `STRATA_EP_PREFILL_PUSH` | flag | `—` | opt-in | sycl | INTEL.md:733 | Opt-in (=1, with STRATA_EP_PREFILL_REDUCE=1), off by default: peer writes reduced prompt MoE rows directly into primary IPC memory with s... |
| `STRATA_EP_PREFILL_REDUCE` | flag | `—` | opt-in | sycl | INTEL.md:733 | Opt-in (=1), off by default: sum peer-owned routed prompt experts to one FP32 row per token on the peer card under --expert-parallel-devi... |
| `STRATA_ESIMD_LV` | int | `2` | default | sycl | — | [auto] tunable with a built-in default 2 (sycl/src/kernels/cuda/qsa_prompt_attn_esimd.dp.cpp:419) |
| `STRATA_ES_FAST` | flag | `—` | rollback | sycl | — | Rollback switch (=0) for Battlemage fast ESIMD dense GEMM path (default on). |
| `STRATA_EVICT_VRAM_PAGE_CACHE` | flag | `—` | opt-in | cuda-hip | — | Opt-in consolidated PR #9141 switch (STRATA_EVICT_VRAM_PAGE_CACHE) |
| `STRATA_EXACT` | flag | `—` | opt-in | cuda-hip | — | [int-oneeng-fix] global exact flag of the architecture branch (QSA LSA scan, q4lite master_exact): off by default |
| `STRATA_EXCHANGE_ROTATE` | flag | `—` | opt-in | cpu, cuda-hip, sycl | DETAILS.md:301, DETAILS.md:1490, DETAILS.md:1588 | [reviewed] "Documented opt-in" (#2042) with known warnings. [review-perfprs.md:40] |
| `STRATA_EXPDEC` | flag | `—` | default | cuda-hip | DETAILS.md:1350, DETAILS.md:1586, DETAILS.md:1832 | [auto] on by default for some GPU architectures only (gfx12 src/core/arch_defaults.cpp:54=1); opt-in elsewhere; the variable overrides it |
| `STRATA_EXPDEC_DOWN` | int | `0` | default | cuda-hip | EXPERTDEC.md:4, EXPERTDEC.md:34, EXPERTDEC.md:35 | [reviewed] Defaults to 1 on gfx12, 0 elsewhere; per-arch default with documented off switch. [docs/EXPERTDEC.md:35] |
| `STRATA_EXPDEC_DR` | int | `4` | default | cuda-hip | EXPERTDEC.md:25 | [auto] described as on by default (docs/EXPERTDEC.md:25) |
| `STRATA_EXPDEC_MINB` | int | `STRATA_EXPDEC_MINB` | opt-in | cuda-hip | EXPERTDEC.md:30 | [auto] documented for users (docs/EXPERTDEC.md:30) |
| `STRATA_EXPDEC_MINBLK` | int | `800` | opt-in | cuda-hip | EXPERTDEC.md:27 | [auto] documented for users (docs/EXPERTDEC.md:27) |
| `STRATA_EXPDEC_R` | int | `1` | default | cuda-hip | EXPERTDEC.md:25 | [auto] described as on by default (docs/EXPERTDEC.md:25) |
| `STRATA_EXPDEC_RB` | int | `0` | opt-in | cuda-hip | EXPERTDEC.md:27 | [auto] documented for users (docs/EXPERTDEC.md:27) |
| `STRATA_EXPERT_I8` | string | `—` | rollback | cuda-hip | — | CUDA / HIP, not a user setting. Unset: the HIP cards gfx1030 / gfx1031 / gfx1032 (RX 6000 series RDNA2, no matrix cores) run a prompt lay... |
| `STRATA_EXPERT_I8_KQUANTS` | int | `—` | opt-in | cuda-hip | DETAILS.md:1372, DETAILS.md:1373 | 1 enables Q3_K and 2 enables both Q3_K and Q2_K gate/up and down for tiled int8 prompt experts in CUDA and HIP q4_lite builds at 2048 x 5... |
| `STRATA_EXPERT_NIBBLE` | flag | `—` | opt-in | cuda-hip | OLDER_GPUS.md:200, OLDER_GPUS.md:204, OLDER_GPUS.md:232 | [auto] documented for users (docs/OLDER_GPUS.md:210), 3 more |
| `STRATA_EXPERT_NIBBLE_FMTS` | flag | `—` | opt-in | cuda-hip | OLDER_GPUS.md:224 | [auto] documented for users (docs/OLDER_GPUS.md:234) |
| `STRATA_EXPERT_NIBBLE_RECHECK` | flag | `—` | opt-in | cuda-hip | OLDER_GPUS.md:230 | [auto] documented for users (docs/OLDER_GPUS.md:240) |
| `STRATA_EXPERT_NIBBLE_SKIP` | flag | `—` | opt-in | cuda-hip | OLDER_GPUS.md:223 | [auto] documented for users (docs/OLDER_GPUS.md:233) |
| `STRATA_EXPERT_V2` | flag | `—` | default | cuda-hip, sycl | OLDER_GPUS.md:227, QWEN4_35B.md:482, RADEON_780M.md:87 | [auto] on by default for some GPU architectures only (gfx1151 src/core/arch_defaults.cpp:82=1); opt-in elsewhere; the variable overrides it |
| `STRATA_EXPERT_V2K` | flag | `—` | opt-in | cuda-hip, sycl | QUANTS.md:37, QWEN36.md:119 | [reviewed] Documented opt-in for UD-Q4_K_XL decode, bitwise, 8-31% faster layer experts. [phaseA-tests/AURORA-ROADMAP.md:175] |
| `STRATA_EXP_MODE` | int | `-1` | opt-in | cuda-hip, hip, sycl | AMD_HIP.md:769, OLDER_GPUS.md:228, OLDER_GPUS.md:252 | [reviewed] Users run STRATA_EXP_MODE=8 on sm_75; mode 4 measured slower; documented tuning mode. [_issues_dump/2197.md:564] |
| `STRATA_F16_RANGE` | flag | `—` | opt-in | cuda-hip | AMD_HIP.md:587, README.md:80, README.md:43 | [auto] documented for users (docs/AMD_HIP.md:515) |
| `STRATA_FETCH_THREADS` | int | `—` | opt-in | cuda-hip, sycl | UNSLOTH_Q4.md:234 | [auto] documented for users (docs/UNSLOTH_Q4.md:205) |
| `STRATA_FILE_CACHE_OLD_RULE` | flag | `—` | opt-in | cuda-hip | AMD_HIP.md:592 | [auto] documented for users (docs/AMD_HIP.md:520) |
| `STRATA_FILE_RELEASE` | flag | `—` | opt-in | cuda-hip, sycl | DETAILS.md:291, DETAILS.md:1797, README.md:4 | [auto] documented for users (docs/DETAILS.md:272), 1 more |
| `STRATA_FILE_TIER_HONEST` | flag | `—` | default | cuda-hip | — | [auto] on unless set to 0 (src/core/expert_source.cpp:934) |
| `STRATA_FILE_TIER_IDLE` | int | `—` | rollback | cuda-hip | DETAILS.md:327 | [reviewed] P1.8 default on; "off STRATA_FILE_TIER_IDLE=0" restores old behaviour (v0.2.12). [round0216/PLAN.md:69] |
| `STRATA_FILE_TIER_PROBE` | string | `—` | default | cuda-hip | release-notes-0.2.1.md:49 | [reviewed] Drive probe decides file cache vs unbuffered reads by default since 0.2.1; variable overrides. [docs/release-notes-0.2.1.md:49] |
| `STRATA_FILL_AHEAD` | int | `—` | opt-in | cuda-hip, sycl | DETAILS.md:331 | [auto] documented for users (docs/DETAILS.md:301) |
| `STRATA_FILL_SERIAL` | flag | `—` | default | sycl | INTEL.md:538 | [auto] on unless set to 0 (sycl/src/program/generate.cpp:5095) |
| `STRATA_FLAGB_MEMOP` | flag | `—` | opt-in | cuda | — | Added via consolidated community Qwen4 PR stack. |
| `STRATA_FS_SLOTS` | flag | `—` | opt-in | cuda-hip | BATCHING.md:314, DETAILS.md:1319, DETAILS.md:1839 | [reviewed] Foresight swap space, off by default, documented; measured no gain on one box but kept as option. [phaseA-tests/round0211/RESU... |
| `STRATA_FUSE_DECODE` | flag | `—` | default | cuda-hip | DETAILS.md:1581, NVIDIA_V100.md:72, NVIDIA_V100.md:138 | [auto] on by default for some GPU architectures only (sm_60 src/core/nv_defaults.cpp:50=1); opt-in elsewhere; the variable overrides it |
| `STRATA_FUSE_WAIT` | int | `-1` | default | cuda-hip, hip | DETAILS.md:1418, DETAILS.md:1581, OLDER_GPUS.md:150 | [auto] on by default for some GPU architectures only (sm_60 src/core/nv_defaults.cpp:48=2); opt-in elsewhere; the variable overrides it |
| `STRATA_GB10_GR_DOWN_W1` | int | `0` | opt-in | cuda-hip | — | Opt-in GB10 sm_121 single-warp fused GR down projection (PR #9620). |
| `STRATA_GDN_BV8` | int | `—` | default | cuda-hip | — | On sm_120 desktop (W64): 1-warp BV=8 (512-CTA, 0-barrier, PDL) GDN verify recurrence for T >= value (default 2; 0 disables). |
| `STRATA_GDN_CHUNK` | int | `-1` | opt-in | cuda, cuda-hip | GDN_CONTRACT.md:71, NVIDIA_V100.md:79, RESULTS.md:26 | [reviewed] "The opt-in chunked recurrence on gfx11 and gfx12"; user-visible opt-in. [src/prefill/kernels.cu:2131] |
| `STRATA_GDN_CHUNKED` | flag | `—` | default | cuda-hip, hip | AMD_HIP.md:334, AMD_HIP.md:356, DETAILS.md:1318 | the engine's own default on Linux when every visible card is gfx12 (arch_defaults.cpp gdn_chunked_default_env, applied in generate.cpp; o... |
| `STRATA_GDN_COMMIT_SPLIT` | string | `—` | default | cuda-hip, sycl | — | [auto] on unless set to 0 (src/kernels/cuda/verify_kernels.cu:1182) |
| `STRATA_GDN_CONVL2` | int | `-1` | default | cuda-hip, sycl | INTEL.md:442, RADEON_780M.md:84, STRIX_HALO.md:111 | the engine's own default on Linux CUDA (arch_defaults.cpp gdn_default_env_cuda, applied in generate.cpp; owner yes 2026-11-07; QUAL-GDN K... |
| `STRATA_GDN_DEFERRED` | flag | `—` | opt-in | cuda-hip | — | Opt-in deferred GDN state write-back (R=8 FP32 rank-1 updates) for batch self-commit slots; default off. |
| `STRATA_GDN_FUSE_QK` | int | `—` | opt-in | cuda-hip | — | Added via consolidated community Qwen4 PR stack. |
| `STRATA_GDN_HEAD` | int | `—` | default | cuda-hip, sycl | RADEON_780M.md:84, STRIX_HALO.md:111 | [auto] on by default for some GPU architectures only (gfx12 src/core/arch_defaults.cpp:43=1; gfx1151 src/core/arch_defaults.cpp:69=1); op... |
| `STRATA_GDN_NORM_WARP` | flag | `—` | opt-in | cuda-hip | — | 1-warp-per-row GDN output norm kernel (gdn_out_norm_warp4_kernel: 4 heads/block, zero __syncthreads(), zero SMEM, 4x ILP, bitwise identic... |
| `STRATA_GDN_NOY` | int | `—` | default | hip, sycl | RADEON_780M.md:84, STRIX_HALO.md:111 | [auto] on by default for some GPU architectures only (gfx12 src/core/arch_defaults.cpp:46=1; gfx1151 src/core/arch_defaults.cpp:72=1); op... |
| `STRATA_GDN_PIPELINE` | int | `—` | opt-in | cuda-hip, sycl | GDN_CONTRACT.md:69 | [auto] documented for users (docs/GDN_CONTRACT.md:69) |
| `STRATA_GDN_PIPE_T8` | flag | `—` | opt-in | cuda-hip | DETAILS.md:1635 | Opt-in consolidated PR #9141 switch (STRATA_GDN_PIPE_T8) |
| `STRATA_GDN_PP` | int | `0` | default | hip, sycl | RADEON_780M.md:84, STRIX_HALO.md:111 | [auto] on by default for some GPU architectures only (gfx12 src/core/arch_defaults.cpp:44=2; gfx1151 src/core/arch_defaults.cpp:70=2); op... |
| `STRATA_GDN_REC_HEADS` | flag | `—` | opt-in | cuda-hip, sycl | AMD_HIP.md:362 | [auto] documented for users (docs/AMD_HIP.md:323) |
| `STRATA_GDN_SPLIT` | flag | `2` | default | cuda-hip, sycl | DETAILS.md:1580, NVIDIA_V100.md:57, NVIDIA_V100.md:59 | [reviewed] On by default for gfx1151, gfx12 (=1), and sm_120 wide builds (kVerifyMaxT >= 16, split_min_t = 16 in verify_kernels.cu); opt-... |
| `STRATA_GDN_TC` | flag | `—` | default | cuda-hip | DETAILS.md:1943, DETAILS.md:1951, GDN_CONTRACT.md:64 | the engine's own default on Linux CUDA (arch_defaults.cpp gdn_default_env_cuda, applied in generate.cpp; owner yes 2026-11-07; QUAL-GDN K... |
| `STRATA_GDN_TC75` | int | `—` | opt-in | cuda-hip | — | Opt-in Turing sm_75 GDN Tensor Core prefill path (PR #9937). |
| `STRATA_GDN_TC_ANY_SMS` | int | `—` | opt-in | cuda-hip | — | [checked] opt-in (CUDA): allows the split GDN TC scan to run on <48-SM sm_80+ GPUs (e.g. RTX 3060/4060/5060) across waves; non-bitwise re... |
| `STRATA_GDN_TC_NP` | int | `0` | default | cuda-hip | — | [auto] tunable with a built-in default 3 (src/prefill/kernels.cu:3127) |
| `STRATA_GDN_TC_TILES4` | flag | `—` | opt-in | cuda-hip | — | Automatic 4-tile split tensor-core GDN scan (gdn_tc_scan_8c_kernel<4>: 4 x HV blocks of 4 warps = 128 threads, 8 columns/warp, 512 active... |
| `STRATA_GDN_W64_PIPE` | int | `—` | opt-in | cuda-hip | DETAILS.md:1630 | Pipelined W64 GDN step for windows of 16+ rows (1 / 2 / 4 / 8 warp layouts, 0 off). Unset: off unless a sm_120 card takes the #8211 parts... |
| `STRATA_GDN_XE` | int | `-1` | default | sycl | INTEL.md:337, INTEL.md:529, INTEL.md:626 | [reviewed] "on by default there (Alchemist), =0 off"; =1 on Battlemage was -3.5%. [docs/INTEL.md:257] |
| `STRATA_GFX1030_EXP8` | string | `—` | opt-in | hip | — | opt-in =1 enables EXP_MODE=8 fused gate/up+SwiGLU+q8_1 expert dispatch on RDNA2 (gfx1030..1034) in engine/src/kernels/hip/hip_unsloth_wmm... |
| `STRATA_GFX103_DEFAULTS` | flag | `—` | default | cuda-hip | — | Per-architecture RDNA2 (gfx103x) exact defaults (=0 disables) |
| `STRATA_GFX103_FAST_DEFAULTS` | flag | `—` | opt-in | cuda-hip | — | Opt-in fast RDNA2 (gfx103x) defaults |
| `STRATA_GFX1151_CHUNK` | string | `—` | rollback | hip | release-notes-0.2.3.md:5, STRIX_HALO.md:121, STRIX_HALO_WINDOWS.md:84 | [reviewed] "=0 keeps 6,144": variable restores the old chunk after the new default (v0.2.3). [docs/STRIX_HALO_WINDOWS.md:103] |
| `STRATA_GFX1151_DEFAULTS` | flag | `—` | rollback | cuda-hip, hip | DETAILS.md:1261, STRIX_HALO.md:105, STRIX_HALO.md:149 | [auto] on unless set to 0 (src/core/arch_defaults.cpp:64); rollback wording at code; name first appears in v0.1.40.1 |
| `STRATA_GFX11_CHUNK` | flag | `—` | opt-in | hip | — | HIP RDNA3/3.5 chunking override read in engine/src/program/generate.cpp:4543,4571 |
| `STRATA_GFX11_DEFAULTS` | flag | `—` | rollback | cuda-hip, hip | — | default on in engine/include/strata/core/gfx11_extra.hpp:29 and engine/src/kernels/cuda/dflash2.cu:558; =0 disables bundled gfx11 tuning ... |
| `STRATA_GFX11_EXP8` | string | `—` | rollback | hip | — | default on for RDNA3/3.5 in engine/src/kernels/cuda/iq_kernels.cu:6447; =0 rolls back 8-expert gfx11 fused dispatch |
| `STRATA_GFX11_WMMA_DEFAULTS` | flag | `—` | rollback | cuda-hip, hip | — | RDNA3/3.5 WMMA defaults switch in engine/include/strata/core/gfx11_extra.hpp:35 and engine/src/kernels/cuda/dflash2.cu:559; =0 disables W... |
| `STRATA_GFX12_CHUNK` | string | `—` | opt-in | hip | DETAILS.md:1258 | [auto] documented for users (docs/DETAILS.md:1054) |
| `STRATA_GFX12_DEFAULTS` | flag | `—` | rollback | cuda-hip, hip | AMD_HIP.md:188, DETAILS.md:1258, DETAILS.md:1259 | [reviewed] Turns off the gfx1200/1201 default switch set (0 restores previous behaviour). [phaseA-tests/notes-142-amd.md:15] |
| `STRATA_GFX12_EXP8` | string | `—` | rollback | hip | — | default on for RDNA4 (gfx1200/gfx1201) in engine/src/kernels/hip/hip_unsloth_wmma.cu; =0 rolls back EXP_MODE=8 fused dispatch |
| `STRATA_GFX12_RING` | flag | `—` | opt-in | hip | DETAILS.md:1260 | [auto] documented for users (docs/DETAILS.md:1056) |
| `STRATA_GFX12_WMMA_DEFAULTS` | flag | `—` | default | cuda-hip | — | Per-architecture RDNA4 (gfx12) native WMMA prompt defaults (=0 disables) |
| `STRATA_GFX906_ATTN_QUERY_SWIZZLE` | flag | `—` | opt-in | hip | AMD_HIP.md:745, README.md:17 | [reviewed] Documented gfx906 attention switch set by hand in AMD_HIP.md. [docs/AMD_HIP.md:558] |
| `STRATA_GFX906_ATTN_REDUCE12` | flag | `—` | opt-in | hip | AMD_HIP.md:745 | [reviewed] Documented gfx906 attention switch, opt-in =1. [docs/AMD_HIP.md:558] |
| `STRATA_GRAPH_PRIO` | int | `0` | default | cuda | DETAILS.md:1936 | [reviewed] Documented in the DETAILS settings table as =1 graph node priority. [docs/DETAILS.md:1622] |
| `STRATA_GREEN_PREFILL_MIN_TOKENS` | int | `512` | opt-in | cuda | BATCHING.md:227 | Minimum concurrent prefill chunk size in tokens when the CUDA partition is active. Unset or empty means 512. Zero or negative allows ever... |
| `STRATA_GREEN_PREFILL_SMS` | int | `0` | opt-in | cuda | BATCHING.md:224 | Requested CUDA prefill SM count, rounded up to alignment and capped to leave room for decode. Unset, empty or nonpositive disables partit... |
| `STRATA_GRID_PAD` | flag | `—` | opt-in | hip | AMD_HIP.md:917 | Added via consolidated community Qwen4 PR stack. |
| `STRATA_GR_DOWN_NOSPILL` | flag | `—` | opt-in | cuda-hip | — | CUDA opt-in (default 0) zero-spill 0-ULP per-T schedule for Q8_0 hyper-connection down (gr_down_q8_nospill_kernel / gr_down_q8_fast_kerne... |
| `STRATA_GR_DOWN_RPW` | int | `4` | rollback | cuda-hip | — | Hyper-connection down kernel (gr_down_q8_fast_kernel), rows per warp. 1 gives four times the blocks of 4 at T=1 on a 170-SM card; per-row... |
| `STRATA_GR_DOWN_TG` | int | `-1` | opt-in | cuda-hip | DETAILS.md:1417, DETAILS.md:1582, DETAILS.md:1583 | [reviewed] STRATA_GR_DOWN_TG=2 is an existing measured +2.4% tuning option. [phaseA-tests/notes-147-l620.md:106] |
| `STRATA_GR_FUSED` | flag | `—` | opt-in | cuda-hip, sycl | INTEL.md:55, INTEL.md:710, README.md:82 | default off in engine/src/kernels/cuda/rdna_gr.cu:514,575; opt-in fused RDNA gated-recurrent kernel |
| `STRATA_GR_LARGE_GRF` | flag | `—` | default | sycl | INTEL.md:56 | [reviewed] "default on Alchemist"; variable only tunes/turns off. [notes-145-pp-sycl.md:11] |
| `STRATA_GR_Q32_G` | int | `1` | default | cuda-hip | — | [auto] on by default for some GPU architectures only (gfx12 src/core/arch_defaults.cpp:59=2); opt-in elsewhere; the variable overrides it |
| `STRATA_GR_Q8_DOWN_MODE` | int | `0` | opt-in | cuda-hip | DETAILS.md:1580, NVIDIA_V100.md:51, NVIDIA_V100.md:57 | PR #6529: Volta sm_70 fused_gr Q8_0 down-projection kernel mode |
| `STRATA_GR_Q8_PFS` | int | `-1` | default | cuda-hip | — | [auto] on by default for some GPU architectures only (gfx12 src/core/arch_defaults.cpp:60=1; gfx1151 (Windows) src/core/arch_defaults.cpp... |
| `STRATA_GR_Q8_UP_COLS` | int | `0` | opt-in | cuda-hip | DETAILS.md:1580, NVIDIA_V100.md:51, NVIDIA_V100.md:57 | PR #6529: Volta sm_70 fused_gr Q8_0 gate/up column tiling |
| `STRATA_GR_Q8_UP_MODE` | int | `1` | opt-in | cuda-hip | DETAILS.md:1580, NVIDIA_V100.md:51, NVIDIA_V100.md:57 | PR #6529: Volta sm_70 fused_gr Q8_0 gate/up kernel mode |
| `STRATA_GR_R2` | int | `2` | default | cuda-hip | — | [auto] tunable with a built-in default 2 (src/kernels/cuda/fused_gr.cu:1595) |
| `STRATA_GR_RDNA` | flag | `—` | opt-in | cuda-hip | — | RDNA gated-recurrent kernel override in engine/src/kernels/cuda/rdna_gr.cu:550 |
| `STRATA_GR_SPLIT` | flag | `—` | opt-in | hip | AMD_HIP.md:774 | [reviewed] Code: "gfx906, opt-in STRATA_GR_SPLIT=1", ~3% faster per verify window. [src/kernels/cuda/fused_gr.cu] |
| `STRATA_GR_UP75` | int | `-1` | default | cuda-hip | DETAILS.md:1417, DETAILS.md:1579, DETAILS.md:1581 | [auto] on by default for some GPU architectures only (sm_86 src/core/nv_defaults.cpp:36=1; sm_60 src/core/nv_defaults.cpp:51=1); opt-in e... |
| `STRATA_GR_V3` | int | `500` | rollback | cuda-hip, sycl | DETAILS.md:1356, INTEL.md:55, README.md:29 | [reviewed] On by default since 0.2.7 on cc 12.0 cards over 13 GiB; variable turns it off elsewhere on. [docs/DETAILS.md:1117] |
| `STRATA_GR_V70` | int | `—` | opt-in | cuda-hip | NVIDIA_V100.md:77 | Volta (sm_70) only: the token-split hyper-connection read (a warp per row and token); fused_gr_check compares it bit for bit with the def... |
| `STRATA_GU_NT512` | flag | `—` | rollback | cuda-hip | AMD_HIP.md:666 | The decode expert kernels of the native GGUF path (native_gu_fused_kernel for gate/up, native_down_lds_kernel for down) run 512 threads (... |
| `STRATA_GU_SWIGLU` | int | `-1` | default | cuda-hip | DETAILS.md:1579, DETAILS.md:1582, DGX_SPARK_LINUX.md:124 | [auto] on by default for some GPU architectures only (sm_86 src/core/nv_defaults.cpp:37=1); opt-in elsewhere; the variable overrides it |
| `STRATA_HALO_Q4` | flag | `—` | opt-in | cuda-hip, hip | QWEN4_35B.md:522, QWEN4_35B.md:526, QWEN4_35B.md:528 | Opt-in (any value but 0/false/off/no) for the Strix Halo (Radeon 8060S, gfx1151, 40 CUs / 20 WGPs, integrated) Qwen4 speed paths of strat... |
| `STRATA_HALO_Q4_ACTQ8` | flag | `—` | rollback | cuda-hip | — | Sub-switch of STRATA_HALO_Q4=1 (only read on a Strix Halo with the master switch on; strata-q4-lite), fast form: Q8_1 (v_dot4) activation... |
| `STRATA_HALO_Q4_ATTN_BATCH` | string | `—` | rollback | cuda-hip | — | Sub-switch of STRATA_HALO_Q4=1 (only read on a Strix Halo with the master switch on; strata-q4-lite): queries per attention batch (defaul... |
| `STRATA_HALO_Q4_ATTN_GRAPH` | flag | `—` | rollback | cuda-hip | — | Sub-switch of STRATA_HALO_Q4=1 (only read on a Strix Halo with the master switch on; strata-q4-lite): capture the attention batch in the ... |
| `STRATA_HALO_Q4_BATCH_MIXERS` | flag | `—` | rollback | cuda-hip | — | Sub-switch of STRATA_HALO_Q4=1 (only read on a Strix Halo with the master switch on; strata-q4-lite): batched GDN and attention mixers fo... |
| `STRATA_HALO_Q4_BUCKET_MOE` | flag | `—` | rollback | hip | — | Sub-switch of STRATA_HALO_Q4=1 (only read on a Strix Halo with the master switch on; strata-q4-lite), fast form: the bucketed hybrid MoE ... |
| `STRATA_HALO_Q4_CHUNK4K` | flag | `—` | rollback | hip | — | Sub-switch of STRATA_HALO_Q4=1 (only read on a Strix Halo with the master switch on; strata-q4-lite), fast form: a 4096-token prefill chu... |
| `STRATA_HALO_Q4_DENSE_Q8` | flag | `—` | rollback | cuda-hip | — | Sub-switch of STRATA_HALO_Q4=1 (only read on a Strix Halo with the master switch on; strata-q4-lite), fast form: Q8_1 activations for the... |
| `STRATA_HALO_Q4_DIRX` | flag | `—` | rollback | hip | — | Sub-switch of STRATA_HALO_Q4=1 (only read on a Strix Halo with the master switch on; strata-q4-lite): the register-direct wave32 int8 exp... |
| `STRATA_HALO_Q4_DIR_WIRE` | flag | `—` | rollback | hip | — | Sub-switch of STRATA_HALO_Q4=1 (only read on a Strix Halo with the master switch on; strata-q4-lite): the halo wire-code path of the regi... |
| `STRATA_HALO_Q4_EXACT` | string | `—` | opt-in | cuda-hip, hip | QWEN4_35B.md:522, QWEN4_35B.md:526, QWEN4_35B.md:539 | With STRATA_HALO_Q4=1: the lossless parts only. Same greedy answers as the switch off (checked: golden KL 0.000000 over 36 probes per bui... |
| `STRATA_HALO_Q4_GDN_BF16` | flag | `—` | rollback | cuda-hip | — | Sub-switch of STRATA_HALO_Q4=1 (only read on a Strix Halo with the master switch on; strata-q4-lite), fast form: BF16 recurrent GDN state... |
| `STRATA_HALO_Q4_GDN_H16` | flag | `—` | rollback | hip | — | Sub-switch of STRATA_HALO_Q4=1 (only read on a Strix Halo with the master switch on; strata-q4-lite), fast form: FP16 chunked WMMA GDN pr... |
| `STRATA_HALO_Q4_GRAPH` | flag | `—` | rollback | cuda-hip, hip | — | Sub-switch of STRATA_HALO_Q4=1 (only read on a Strix Halo with the master switch on; strata-q4-lite): every decode step on hipGraphs on o... |
| `STRATA_HALO_Q4_HC_PF` | flag | `—` | rollback | cuda-hip | — | Sub-switch of STRATA_HALO_Q4=1 (only read on a Strix Halo with the master switch on; strata-q4-lite), fast form: the 4-pass int8 WMMA hyp... |
| `STRATA_HALO_Q4_HC_Q8` | flag | `—` | rollback | cuda-hip | — | Sub-switch of STRATA_HALO_Q4=1 (only read on a Strix Halo with the master switch on; strata-q4-lite), fast form: Q8_1 down / inject in th... |
| `STRATA_HALO_Q4_INJECT_EXACT` | flag | `—` | opt-in | cuda-hip | QWEN4_35B.md:538 | Qwen4 HC injection on the Radeon 8060S with STRATA_HALO_Q4=1 and rocBLAS 5.5.0.cd957402. Use 1 to compare the first call and each shape c... |
| `STRATA_HALO_Q4_KV_AUTO` | flag | `—` | rollback | cuda-hip | — | Sub-switch of STRATA_HALO_Q4=1 (only read on a Strix Halo with the master switch on; strata-q4-lite), fast form, 2 or more slots: pick a ... |
| `STRATA_HALO_Q4_MTP_BITS` | flag | `—` | rollback | cuda-hip | — | Sub-switch of STRATA_HALO_Q4=1 (only read on a Strix Halo with the master switch on; strata-q4-lite): bits of the MTP drafter's trunk mat... |
| `STRATA_HALO_Q4_MTP_HEAD_Q4` | flag | `—` | rollback | cuda-hip | — | Sub-switch of STRATA_HALO_Q4=1 (only read on a Strix Halo with the master switch on; strata-q4-lite): the MTP draft head as a Q4_G64 matr... |
| `STRATA_HALO_Q4_MTP_Q8` | flag | `—` | rollback | cuda-hip | — | Sub-switch of STRATA_HALO_Q4=1 (only read on a Strix Halo with the master switch on; strata-q4-lite), fast form: Q8_1 activations for the... |
| `STRATA_HALO_Q4_MTP_TAIL` | flag | `—` | rollback | cuda-hip | — | Sub-switch of STRATA_HALO_Q4=1 (only read on a Strix Halo with the master switch on; strata-q4-lite): a 4-position tail of the MTP drafte... |
| `STRATA_HALO_Q4_MTP_VOCAB` | flag | `—` | opt-in | cuda-hip | — | Sub-switch of STRATA_HALO_Q4=1 (only read on a Strix Halo with the master switch on; strata-q4-lite): shortlist the draft head to this ma... |
| `STRATA_HALO_Q4_PACK` | flag | `—` | opt-in | cuda-hip | — | Sub-switch of STRATA_HALO_Q4=1 (only read on a Strix Halo with the master switch on; strata-q4-lite): keep the packed S8_K copies (+1.88 ... |
| `STRATA_HALO_Q4_PAGED_KV` | flag | `—` | rollback | cuda-hip | — | Sub-switch of STRATA_HALO_Q4=1 (only read on a Strix Halo with the master switch on; strata-q4-lite): the paged-KV radix arena for 2 or m... |
| `STRATA_HALO_Q4_PA_FAST` | flag | `—` | opt-in | hip | — | Sub-switch of STRATA_HALO_Q4=1 (fast form): set to 0 to keep hi+lo split WMMA prompt attention on Strix Halo. |
| `STRATA_HALO_Q4_PF_I8_NS` | flag | `—` | opt-in | hip | — | Sub-switch of STRATA_HALO_Q4=1 (only read on a Strix Halo with the master switch on; strata-q4-lite), fast form: slices of the register-d... |
| `STRATA_HALO_Q4_PLD` | string | `—` | opt-in | cuda-hip | — | Sub-switch of STRATA_HALO_Q4=1 (only read on a Strix Halo with the master switch on; strata-q4-lite): the prompt-lookup suffix drafter ne... |
| `STRATA_HALO_Q4_PLE_SEED` | flag | `—` | opt-in | cuda-hip | — | Sub-switch of STRATA_HALO_Q4=1 (only read on a Strix Halo with the master switch on; strata-q4-lite), fast form: seed the PLE hot rows fr... |
| `STRATA_HALO_Q4_RADIX_MAX_MP` | flag | `—` | opt-in | cuda-hip | — | Sub-switch of STRATA_HALO_Q4=1 (only read on a Strix Halo with the master switch on; strata-q4-lite): cap on the physical pages of the ra... |
| `STRATA_HALO_Q4_S6_Q8` | flag | `—` | rollback | cuda-hip | — | Sub-switch of STRATA_HALO_Q4=1 (only read on a Strix Halo with the master switch on; strata-q4-lite), fast form: Q8_1 activations for the... |
| `STRATA_HALO_Q4_S8F_GDN` | flag | `—` | rollback | cuda-hip | — | Sub-switch of STRATA_HALO_Q4=1 (only read on a Strix Halo with the master switch on; strata-q4-lite), fast form: gdn.qkv and gdn.z throug... |
| `STRATA_HALO_Q4_SCORES_MIN` | int | `—` | opt-in | hip | — | Sub-switch of STRATA_HALO_Q4=1: minimum active QSA block count for the exact 4-lanes/query scorer on Strix Halo (default 1024). |
| `STRATA_HALO_Q4_SCREEN` | flag | `—` | opt-in | cuda-hip | — | Sub-switch of STRATA_HALO_Q4=1 (only read on a Strix Halo with the master switch on; strata-q4-lite), fast form: load the MTP vocabulary ... |
| `STRATA_HALO_Q4_SCREEN_ROWS` | flag | `—` | opt-in | cuda-hip | — | Sub-switch of STRATA_HALO_Q4=1 (only read on a Strix Halo with the master switch on; strata-q4-lite): rows of the MTP vocabulary screen (... |
| `STRATA_HALO_Q4_SELECT_WMMA` | string | `—` | opt-in | hip | — | Sub-switch of STRATA_HALO_Q4=1 (fast form): opt-in (=1) to use the WMMA QSA block scorer on Strix Halo. |
| `STRATA_HALO_Q4_TWO_PASS` | flag | `—` | rollback | cuda-hip | — | Sub-switch of STRATA_HALO_Q4=1 (only read on a Strix Halo with the master switch on; strata-q4-lite), fast form: the two-pass int8 QSA bl... |
| `STRATA_HALO_Q4_TWO_PASS_SB` | string | `—` | opt-in | cuda-hip | — | Sub-switch of STRATA_HALO_Q4=1 (only read on a Strix Halo with the master switch on; strata-q4-lite), fast form: candidate super-block si... |
| `STRATA_HALO_Q4_WIN_GRP` | flag | `—` | rollback | cuda-hip | — | Sub-switch of STRATA_HALO_Q4=1 (only read on a Strix Halo with the master switch on; strata-q4-lite): verify windows of this many rows or... |
| `STRATA_HALO_SF4_TRUNK` | string | `—` | opt-in | hip | — | HIP opt-in for the Strix Halo (gfx1151), off by default; the master switch also checks the real card (arch, memory, name) and refuses cle... |
| `STRATA_HANDOFF_PIPE` | int | `0` | opt-in | cuda-hip | BATCHING.md:149 | [auto] documented for users (docs/BATCHING.md:124) |
| `STRATA_HCD_EXACT` | flag | `—` | default | cuda-hip, sycl | RADEON_780M.md:80, STRIX_HALO.md:112, README.md:7 | [auto] on by default for some GPU architectures only (gfx1151 src/core/arch_defaults.cpp:74=1); opt-in elsewhere; the variable overrides it |
| `STRATA_HC_BF16TC` | int | `—` | default | cuda-hip | — | Default-on on sm_80+ via nv_defaults: native BF16 Tensor Core HC read (PR #9876). |
| `STRATA_HC_CHECK` | flag | `—` | default | sycl | — | [auto] on unless set to 0 (sycl/src/kernels/cuda/fused_gr.dp.cpp:2451) |
| `STRATA_HC_PERSIST` | int | `—` | opt-in | cuda-hip | AMD_HIP.md:313, AMD_HIP.md:591, AMD_HIP.md:1000 | Opt-in for measurement on gfx103x (HIP only); refused on gfx11/12. On CUDA it is a no-op that logs 'off here: the persistent read is HIP-... |
| `STRATA_HC_Q8` | flag | `—` | default | cuda-hip, metal, sycl | AMD_HIP.md:333, AMD_HIP.md:928, INTEL.md:709 | on by default on CUDA when the GGUF carries the hyper-connection projections as Q8_0 (an Unsloth UD-* file; generate.cpp via NativeDense:... |
| `STRATA_HC_Q8_ALL_STAGES` | flag | `—` | rollback | cuda-hip | — | [reviewed] Stage-local HC_Q8 retained default-on; =1 restores all-stage Q8 behaviour. [phaseA-tests/round0216/RESULTS-MULTI.md:14] |
| `STRATA_HC_Q8_BF16TC` | int | `—` | opt-in | cuda-hip | — | opt-in BF16 tensor-core Q8 hidden-combine kernel in engine/src/kernels/cuda/fused_gr.cu:3948 |
| `STRATA_HC_Q8_FAST` | string | `0` | opt-in | cuda-hip | DETAILS.md:1635 | The q4_lite sm_120 HC-Q8 fast mid/up path: 1 = PDL gr_mid + DSM cluster gr_up, 2 = the non-cluster fast path, 0 = off. Unset: follows STR... |
| `STRATA_HC_Q8_Q4` | int | `-1` | opt-in | cuda-hip | DETAILS.md:1634 | 1 = the q4 HC-Q8 down kernel (gr_down_q8_q4) and its 4-CTA cluster up read in a q4_lite CUDA build on sm_120 (STRATA_Q4_OPT on); unset / ... |
| `STRATA_HC_Q8_TC` | int | `—` | opt-in | cuda-hip | — | opt-in tensor-core Q8 hidden-combine kernel in engine/src/kernels/cuda/fused_gr.cu:3907 |
| `STRATA_HC_Q8_UP_FAST` | int | `0` | opt-in | cuda-hip | — | Opt-in 0-ULP decoupled Q8_0 HC up path on q4_lite CUDA (0=off default, 1=fast with 4-CTA DSM cluster, 2=fast without cluster). Pairs exac... |
| `STRATA_HC_REQ8` | flag | `—` | opt-in | cuda-hip, metal | DETAILS.md:1357, DETAILS.md:1832, README.md:56 | [auto] documented for users (docs/DETAILS.md:1118), 1 more |
| `STRATA_HC_SOA128` | string | `—` | opt-in | cuda-hip | DETAILS.md:1635 | Opt-in consolidated PR #9141 switch (STRATA_HC_SOA128) |
| `STRATA_HC_UPMIX` | flag | `—` | default | cuda-hip, sycl | AMD_HIP.md:520, DETAILS.md:1354, DETAILS.md:1832 | [auto] on by default for some GPU architectures only (? src/core/arch_defaults.cpp:167=1; gfx1151 (Windows) src/core/arch_defaults.cpp:17... |
| `STRATA_HC_WIDE` | int | `1` | default | cuda-hip | — | [reviewed] Single-pass wide Q8 hyper-connection path for T=9..64 verify windows; set =0 to fall back to 8-row slices. [engine/src/kernels... |
| `STRATA_HC_WIDE_DOWN_KS` | int | `1` | default | cuda-hip | — | [reviewed] K-split Q8 down projection inside wide hyper-connection path on sm_80+; set =0 to use dense_i8_tc_mmvq. [engine/src/kernels/cu... |
| `STRATA_HC_WIDE_FUSED` | string | `—` | default | cuda-hip | — | [reviewed] Fused PDL wide-64 Q8 hyper-connection pipeline (SMEM norm, folded BF16/Q8 inject, fused Q8_0 up+mix+Q8_1) default 1 on desktop... |
| `STRATA_HEAD_HOST` | flag | `—` | opt-in | cuda-hip | — | [reviewed] "SHORT OF VRAM: the head in mapped pinned host memory"; off unless set, user-facing spill option. [src/core (code comment)] |
| `STRATA_HEAD_HOST_OFF` | flag | `—` | default | cuda-hip | — | [reviewed] Layer-split spill step 5 (head on host) is the behaviour; variable turns it off. [src/program/generate.cpp] |
| `STRATA_HEAD_WIDE2` | flag | `—` | opt-in | cuda-hip | — | [reviewed] Opt-in wide-window LM head GEMM dispatch path on sm_80+; set =1 to enable. [engine/src/kernels/cuda/dense_i8_tc.cu:2191] |
| `STRATA_HGEMM_CHECK` | int | `0` | opt-in | cuda | — | Opt-in diagnostic check for Pascal sm_60 HFMA2 cublasHgemm prefill (PR #9952). |
| `STRATA_HGEMM_SM60` | int | `0` | opt-in | cuda | — | Opt-in Pascal sm_60 native HFMA2 cublasHgemm prefill (PR #9952). |
| `STRATA_HIPBLASLT` | int | `—` | rollback | hip | — | Inkling2 HIP hipBLASLt dispatch toggle in engine/src/inkling2/hip/ink_hip_blaslt.hpp:62; =0 rolls back to custom HIP GEMM |
| `STRATA_HIPBLASLT_MIN_M` | int | `8` | default | hip | — | code_default=8 in engine/src/inkling2/hip/ink_hip_backend.hip.cpp:631; minimum M for Inkling2 hipBLASLt dispatch |
| `STRATA_HIPBLASLT_MOE_MIN_B` | int | `999999` | opt-in | hip | — | code_default=999999 in engine/src/inkling2/hip/ink_hip_backend.hip.cpp:638; opt-in batch threshold for unpack-once hipBLASLt MoE |
| `STRATA_HIPBLASLT_TABLE` | flag | `—` | default | hip | AMD_HIP.md:91, AMD_HIP.md:92, RADEON_780M.md:62 | the engine finds tuning/<arch>-hipblaslt-<version>.txt beside its executable by itself on gfx1151 (owner 2026-10-19); on another card onl... |
| `STRATA_HIPBLASLT_TUNING` | flag | `—` | opt-in | hip, sycl | AMD_HIP.md:93, AMD_HIP.md:229, AMD_HIP.md:636 | [auto] documented for users (docs/AMD_HIP.md:93), 7 more |
| `STRATA_HIPBLASLT_VERBOSE` | string | `—` | opt-in | hip, sycl | AMD_HIP.md:811, AMD_HIP.md:848, METHOD-AND-DISCLOSURES.md:150 | [auto] documented for users (docs/AMD_HIP.md:625) |
| `STRATA_HIP_ADAPT_KERNEL_COPY` | flag | `—` | opt-in | hip, sycl | AMD_HIP.md:300, AMD_HIP.md:314, DETAILS.md:1339 | [reviewed] "Opt-in: does the adaptive swaps copies with a kernel instead of SDMA (#884, 2x gfx1030 hang)". [release-v0.1.40.md:45] |
| `STRATA_HIP_CPU_SPLIT` | flag | `—` | rollback | hip | — | strata-inkling HIP hybrid decode (0221 INKSPEED, #6727): every single-token RAM expert job is split over row slices of the CPU pool and s... |
| `STRATA_HIP_DYNAMIC_QUEUES` | flag | `—` | opt-in | cuda-hip | README.md:9 | AMD HIP: by default the engine sets DEBUG_HIP_DYNAMIC_QUEUES=0 before HIP init to avoid RDNA4 dynamic-queue copy/compute serialization (#... |
| `STRATA_HIP_EXP8` | string | `—` | rollback | hip | — | global HIP override for EXP_MODE=8 fused dispatch across RDNA2-4 in engine/src/kernels/hip/hip_unsloth_wmma.cu (=0 disables on gfx11/gfx1... |
| `STRATA_HIP_FAST_DEC` | flag | `—` | default | cuda-hip | README.md:29, README.md:82 | enabled by default on gfx1151 Windows via engine/src/core/arch_defaults.cpp:212 (read in rdna_gr.cu:551, rdna_mmvq.cu:375) |
| `STRATA_HIP_GRAPH_1STREAM` | flag | `—` | opt-in | hip | — | [int-oneeng-fix] architecture-branch switch (0.2.30 arch): off by default (HIP: single-stream graph for older ROCm stacks) |
| `STRATA_HIP_KV_FP8_SMALL` | flag | `—` | opt-in | hip | INKLING_KV.md:100 | HIP cards of 13 GB and less keep an FP16 K/V by default (lossless: FP8 K/V costs KLD 0.005-0.09 against FP16); =1 gives them the FP8 K/V ... |
| `STRATA_HIP_MAPPED_COHERENT` | flag | `—` | rollback | cuda-hip, hip | — | default on in engine/src/hy4flash/run/hy4_gpu.h:377 and engine/include/strata/hip_compat/cuda_runtime.h:133; =0 disables coherent host-ma... |
| `STRATA_HIP_MMVQ_IL` | int | `0` | opt-in | cuda-hip | — | #9686: =1 runs native_mmvq_il (the interleaved Q8_1 decode MMVQ) on a wave32 AMD card (RDNA2-4, warpSize 32; the sm_80 row table); unset ... |
| `STRATA_HIP_MOE_I8` | int | `—` | default | hip | — | enabled by default on RDNA4 (gfx120x), off on RDNA3/3.5 in engine/src/inkling2/hip/ink_hip_backend.hip.cpp:644; env overrides |
| `STRATA_HIP_PROMPT_F16` | flag | `—` | default | hip, sycl | AMD_HIP.md:313, AMD_HIP.md:587, AMD_HIP.md:588 | on by default for a Radeon 780M (gfx1103, integrated, Linux) and for the discrete RX 6000 cards (gfx1030 / gfx1031 / gfx1032, #5151) (inc... |
| `STRATA_HIP_QUEUE_PRIME` | flag | `—` | rollback | cuda-hip | AMD_HIP.md:338, release-notes-0.2.1.md:46, release-notes-0.2.2.md:23 | [reviewed] HIP queue priming became default on R9700 Linux in 0.2.1; variable forces or sets it. [docs/release-notes-0.2.1.md:46] |
| `STRATA_HIP_RDNA2_GEMM` | flag | `—` | rollback | hip | — | RDNA2 (gfx103x) dense BF16 GEMM, 64x64 fdot2 tiles; bit-identical to the old kernel (KLD 0), prefill +16-22%. =0 restores the old kernel ... |
| `STRATA_HIP_RDNA2_MOE` | flag | `—` | opt-in | hip | — | RDNA2 (gfx103x) tiled grouped-MoE prefill kernels (batches of 96 rows and more): OPT-IN, =1 enables. Not bit-identical to the old kernels... |
| `STRATA_HIP_ROUTER_FAST` | flag | `—` | default | hip, sycl | — | [auto] on unless set to 0 (src/kernels/cuda/router_top10.cu:429) |
| `STRATA_HIP_ROUTER_OLD` | flag | `—` | opt-in | cuda-hip, sycl | AMD_HIP.md:336 | [auto] documented for users (docs/AMD_HIP.md:309) |
| `STRATA_HIP_VMM` | string | `—` | default | cuda-hip | DETAILS.md:254 | HIP virtual memory management. Off by default on Windows HIP and Linux gfx103x; STRATA_HIP_VMM=1 opts in, STRATA_HIP_VMM=0 turns it off e... |
| `STRATA_HIP_WMMA` | flag | `—` | default | cuda-hip, hip, sycl | AMD_HIP.md:162, AMD_HIP.md:329, AMD_HIP.md:516 | [auto] on by default for some GPU architectures only (? src/core/arch_defaults.cpp:163=1; gfx1151 (Windows) src/core/arch_defaults.cpp:17... |
| `STRATA_HIP_WMMA_MIN_Q` | int | `—` | opt-in | hip | AMD_HIP.md:329 | [auto] documented for users (docs/AMD_HIP.md:302) |
| `STRATA_HMMA_GROUPED` | flag | `—` | default | cuda-hip | — | Default-on on sm_70/sm_75 via nv_defaults: cleanroom 4P+8C HMMA grouped Q4S experts. |
| `STRATA_HOME` | flag | `—` | default | cuda-hip | INSTALL.md:134, design-improvements-2026-10-05.md:553, design-improvements-2026-10-05.md:922 | The Strata home folder (default ~/.strata, USERPROFILE/.strata on Windows). strata-q4-lite reads it only to place the per-user expert usa... |
| `STRATA_HOST_CORE` | flag | `—` | opt-in | cuda-hip, sycl | DETAILS.md:1336, DETAILS.md:1587 | [auto] documented for users (docs/DETAILS.md:1097), 1 more |
| `STRATA_HOST_UNCACHED` | flag | `—` | opt-in | sycl | — | SYCL header environment switch scanned from engine/sycl/include. |
| `STRATA_HY4_FLASH_GRAPHS` | flag | `—` | opt-in | cuda-hip | — | added with the Hy4-Flash GGUF engine (f-hy4-e2e); not classified yet |
| `STRATA_HY4_FLASH_PHASES` | flag | `—` | opt-in | cuda-hip | — | added with the Hy4-Flash GGUF engine (f-hy4-e2e); not classified yet |
| `STRATA_HY4_FLASH_VERIFY_PER_QUERY` | flag | `—` | opt-in | cuda-hip | — | added with the Hy4-Flash GGUF engine (f-hy4-e2e); not classified yet |
| `STRATA_HY4_PEER_XMX` | flag | `—` | opt-in | sycl | INTEL.md:735 | Opt-in (=1), off by default: async dual-GPU grouped-XMX peer prefill and deduplicated SG16 XMX peer decode on strata-hy4 (engine/src/hy4f... |
| `STRATA_HY4_RAM_GB` | float | `0.0` | opt-in | cuda-hip | — | override host RAM expert arena cap in GiB for strata-hy4 (0 forces GPU+SSD direct streaming) |
| `STRATA_HY4_TAIL_SKIP` | int | `0` | opt-in | cuda-hip | — | Opt-in rank cutoff (1..15) for skipping missed CPU/cold-tier routed experts in Hy4-Flash decode/verify; 0 = off by default (exact lossless). |
| `STRATA_HY4_VRAM_GB` | float | `—` | opt-in | cuda-hip | — | override VRAM expert budget in GiB for strata-hy4 |
| `STRATA_I8_DBG` | int | `0` | opt-in | sycl | INTEL_INT8_EXPERTS.md:27 | [auto] documented for users (docs/INTEL_INT8_EXPERTS.md:27) |
| `STRATA_I8_DEFER` | flag | `—` | opt-in | cuda-hip | AMD_HIP.md:666 | [reviewed] =1: a streamed prompt entry no token routes to no longer launches the open int8 expert group early (groups were cut into fragm... |
| `STRATA_I8_FORCE` | flag | `—` | default | sycl | INTEL_INT8_EXPERTS.md:26 | [auto] on unless set to 0 (sycl/src/prefill/esimd_moe.dp.cpp:844) |
| `STRATA_I8_GRF` | int | `256` | opt-in | sycl | INTEL_INT8_EXPERTS.md:27 | [auto] documented for users (docs/INTEL_INT8_EXPERTS.md:27) |
| `STRATA_I8_MT` | int | `0` | opt-in | sycl | INTEL_INT8_EXPERTS.md:26 | [auto] documented for users (docs/INTEL_INT8_EXPERTS.md:26) |
| `STRATA_I8_PASCAL_GRID` | flag | `—` | opt-in | cuda-hip | DETAILS.md:1257 | 1: the sm_61 (Pascal GP102/GP104) int8 expert kernel may take a larger tile with a global grid lookup when the shared table does not fit ... |
| `STRATA_I8_SM70` | string | `—` | rollback | cuda-hip | — | The Volta (sm_70) rule of STRATA_EXPERT_I8's prompt kernels: the tile that keeps two blocks per multiprocessor and the big grids read fro... |
| `STRATA_I8_WG` | int | `2` | opt-in | sycl | INTEL_INT8_EXPERTS.md:26 | [auto] documented for users (docs/INTEL_INT8_EXPERTS.md:26) |
| `STRATA_IGPU_DEFAULTS` | flag | `—` | rollback | cuda-hip | AMD_HIP.md:523 | [reviewed] iGPU defaults on gfx1103/1150/1151; =0 turns them all off. [phaseA-tests/notes-153-igpu.md:38] |
| `STRATA_IGPU_PROMPT_SET` | flag | `—` | rollback | cuda-hip | AMD_HIP.md:522, RADEON_780M.md:92, RADEON_780M.md:93 | [reviewed] gfx1151+Windows default prompt set; "STRATA_IGPU_PROMPT_SET=0 turns it off"; flipped 0.2.1. [notes-024-strix-pp.md:5] |
| `STRATA_IL_PAD` | int | `1` | rollback | cuda-hip | — | [reviewed] "bit 0, default on, =0 off" for 6-column padded IQ4_XS kernel (v0.2.10). [blackwell/RESULTS-NEXT.md:52] |
| `STRATA_INK_5060TI_MACRO_BF16` | string | `—` | opt-in | cuda-hip | — | strata-inkling CUDA, RTX 50 (sm_120) fast mode (docs/INKLING_SM120.md): a tuning number or part of the fast mode; has no effect unless ST... |
| `STRATA_INK_5090_DRAFTPOL` | string | `—` | rollback | cuda | — | RTX 5090 C1 tokens-per-ms DFlash 2 draft policy and small-M PDL kernels (on by default on the 5090 row in Fast mode; 0 restores static wi... |
| `STRATA_INK_5090_DRAFTPOL_EXACT` | int | `0` | opt-in | cuda | — | Exact form of STRATA_INK_5090_DRAFTPOL (1 disables the timing-dependent draft policy and lossy 5090 draftpol kernels) |
| `STRATA_INK_5090_PF_ATOMIC` | flag | `—` | rollback | cuda-hip | — | 1 restores the atomic float summation of the MoE output in prefill steps of 1024 rows and more (RTX 5090 family): faster, but the roundin... |
| `STRATA_INK_ATTN_PROBE` | flag | `—` | opt-in | cuda-hip | — | Long-context work (PERF-LONGCTX / LCTX): tensor-core split-K decode attention (TC_ATTN, fast only), one-read verify kernel, KV-first plac... |
| `STRATA_INK_ATTN_PROBE_DUMP` | flag | `—` | opt-in | cuda-hip | — | Long-context work (PERF-LONGCTX / LCTX): tensor-core split-K decode attention (TC_ATTN, fast only), one-read verify kernel, KV-first plac... |
| `STRATA_INK_ATTN_PROBE_DUMP_VISIT` | int | `—` | opt-in | cuda-hip | — | Long-context work (PERF-LONGCTX / LCTX): tensor-core split-K decode attention (TC_ATTN, fast only), one-read verify kernel, KV-first plac... |
| `STRATA_INK_ATTN_PROBE_EVERY` | int | `—` | opt-in | cuda-hip | — | Long-context work (PERF-LONGCTX / LCTX): tensor-core split-K decode attention (TC_ATTN, fast only), one-read verify kernel, KV-first plac... |
| `STRATA_INK_ATTN_PROBE_MAXREC` | int | `—` | opt-in | cuda-hip | — | Long-context work (PERF-LONGCTX / LCTX): tensor-core split-K decode attention (TC_ATTN, fast only), one-read verify kernel, KV-first plac... |
| `STRATA_INK_ATTN_PROBE_MINCTX` | int | `—` | opt-in | cuda-hip | — | Long-context work (PERF-LONGCTX / LCTX): tensor-core split-K decode attention (TC_ATTN, fast only), one-read verify kernel, KV-first plac... |
| `STRATA_INK_ATTN_PROBE_NEEDLE` | flag | `—` | opt-in | cuda-hip | — | Long-context work (PERF-LONGCTX / LCTX): tensor-core split-K decode attention (TC_ATTN, fast only), one-read verify kernel, KV-first plac... |
| `STRATA_INK_B70_KERNELS` | string | `—` | opt-in | sycl | — | Intel Arc: 1 forces the B70 kernel set on a GPU that is not detected as Battlemage (the set is on by default on Battlemage); testing only. |
| `STRATA_INK_B70_OFF` | string | `—` | rollback | sycl | — | Intel Arc Battlemage: 1 turns off every B70 default of 0.2.25 (Level Zero V2, the B70 kernel set, 4096-token prompt steps, 2048-entry SWA... |
| `STRATA_INK_B70_TURBO` | string | `—` | opt-in | cuda-hip, sycl | — | Intel Arc Battlemage: 1 is the same as --turbo for the Arc fast set (Q8_ROW trunk, FP8 hybrid KV, Quest block selection, VNNI XMX); answe... |
| `STRATA_INK_CHUNK_AUTO` | int | `—` | rollback | cuda-hip | — | strata-inkling CUDA (0221 INKCUDA): without --chunk the prefill chunk is picked from the memory left after the experts (2048 / 1024 / 512... |
| `STRATA_INK_DEC_PCIE_SHARE` | float | `—` | default | cuda-hip | — | Fraction of missed MoE experts streamed to GPU over PCIe concurrently with CPU workers during inkling2 decode/verify (-1=auto, 0=off, 0..... |
| `STRATA_INK_DF2_NO_Q4_SCREEN` | flag | `—` | rollback | sycl | — | Intel Arc with DFlash 2: 1 turns the 4-bit candidate screen of the drafter off. |
| `STRATA_INK_DF2_RING_PLAN` | flag | `—` | opt-in | cuda-hip | — | [reviewed] 0.2.25 item 25: 1 = the K/V planner reserves room for the DFlash 2 context rings of every slot the drafter serves (32 on a car... |
| `STRATA_INK_DFLASH2_FORCE` | flag | `—` | opt-in | cuda-hip, hip | MODELS.md:359 | =1 loads DFlash 2 even when the residency-first rule (strata/core/ink_draft_rule.hpp) would not: same as --draft on |
| `STRATA_INK_DRAFTER` | flag | `—` | default | cuda-hip, metal, sycl | INTEL_ARC.md:225 | Inkling drafter: DFlash 2 is the only drafter on CUDA since 0.2.23 (sidecar beside the model); =dspark is the old one where a model file ... |
| `STRATA_INK_DYNAMIC_PINNED_MIB` | int | `0` | opt-in | cuda-hip | DETAILS.md:308 | [reviewed] #7100: N MiB of extra page-locked host RAM for a frequency-replaced cache of streamed experts (native CUDA packs with pageable... |
| `STRATA_INK_ELASTIC_1M` | string | `—` | opt-in | cuda-hip | INKLING_SM120.md:43 | strata-inkling CUDA: the 3-tier elastic K/V cache (VRAM, host RAM, SSD) for 64K to 1M tokens, off unless =1. A separate feature of the lo... |
| `STRATA_INK_ELASTIC_COMPACT` | string | `—` | rollback | cuda-hip | — | strata-inkling CUDA, COMPACT trunk: =0 keeps the COMPACT load without the elastic expert pool. |
| `STRATA_INK_ELASTIC_COMPACT_MAX_CTX` | int | `262144` | opt-in | cuda-hip | — | strata-inkling CUDA, COMPACT elastic pool: the largest context the pool is proven for (default 262144); above it COMPACT keeps its host K/V. |
| `STRATA_INK_ELASTIC_DRAFT_HOST_PCT` | float | `10.0` | opt-in | cuda-hip | — | strata-inkling CUDA, COMPACT elastic pool: percent of the 3072 experts on the host from which the pool counts as hybrid for the drafter (... |
| `STRATA_INK_ELASTIC_EXPERTS` | flag | `—` | rollback | cuda-hip, hip | INKLING_KV.md:64 | strata-inkling CUDA, elastic expert pool (0.2.25): d_sec4 in virtual memory, the global K/V grows on the card and takes 2 MiB chunks from... |
| `STRATA_INK_ELASTIC_HEAT` | flag | `—` | opt-in | cuda-hip | — | strata-inkling CUDA, elastic expert pool: choose the experts to give up by the router's own counts of the last tokens (32-token half-life... |
| `STRATA_INK_ELASTIC_HOST_GIB` | int | `—` | opt-in | hip | — | strata-inkling HIP, elastic pool: size of the pinned host copy of the experts that leave the card, in GiB (1..64). Default: the K/V's def... |
| `STRATA_INK_ELASTIC_MACRO_HOST` | flag | `—` | rollback | cuda-hip | — | strata-inkling CUDA: =0 keeps the generic chunked prefill for the evicted experts (the old behaviour of that lane). |
| `STRATA_INK_ELASTIC_MIN_EXP_MIB` | int | `—` | default | cuda-hip | INKLING_KV.md:65 | strata-inkling CUDA, elastic expert pool: the floor of experts that stay on the card (256..32768 MiB, default 1536). |
| `STRATA_INK_ELASTIC_MULTI` | flag | `—` | rollback | hip | — | strata-inkling HIP: =0 makes the cold experts of a prompt batch take the host-copy path instead of extra passes of the batched MoE kernel... |
| `STRATA_INK_ELASTIC_STAGE` | flag | `—` | rollback | hip | — | strata-inkling HIP: =0 turns off the in-visit staging of cold experts at decode (B == 1); the layers that lost experts then take the host... |
| `STRATA_INK_EXACT` | flag | `—` | default | cuda-hip | INKLING_KV.md:58, INKLING_KV.md:86 | strata-inkling CUDA hybrid (0221 INKPLACE): which lane computes the cold experts. Unset (default) = speed-first: a short launch probe tim... |
| `STRATA_INK_EXACT_GRAPH` | flag | `—` | rollback | cuda-hip | — | strata-inkling CUDA hybrid exact mode (0221 INKPLACE): the cold experts' copies run inside the decode CUDA graph; =0 keeps the eager copy... |
| `STRATA_INK_EXACT_ROWS` | flag | `—` | rollback | hip | — | Inkling HIP engine. Unset (default): while a DSpark verify window runs, every linear layer, the attention, the router and the MoE use the... |
| `STRATA_INK_FAST_KERNELS` | flag | `—` | opt-in | cuda-hip, hip | AMD_HIP.md:446 | Opt-in fast kernel set of the card (--fast-kernels; Terminal: strata launch --fast-kernels). On a verified Radeon AI PRO R9700 it turns o... |
| `STRATA_INK_GGUF_CHUNK256` | flag | `—` | rollback | cuda-hip, hip | — | GSQ-RCO IQ-type GGUF experts (GSQ lane): tensor-core prefill kernels, type-specialised decode kernels, compact trunk and 256-token chunk.... |
| `STRATA_INK_GGUF_COMPACT` | flag | `—` | rollback | cuda-hip | — | GSQ-RCO IQ-type GGUF experts (GSQ lane): tensor-core prefill kernels, type-specialised decode kernels, compact trunk and 256-token chunk.... |
| `STRATA_INK_GGUF_DP4A` | flag | `—` | opt-in | sycl | — | Intel Arc Battlemage fast set: 1 uses the dp4a decode kernels for every GGUF expert type (by default only Q6_K); answers differ slightly. |
| `STRATA_INK_GGUF_SPEC` | flag | `—` | rollback | cuda-hip | — | GSQ-RCO IQ-type GGUF experts (GSQ lane): tensor-core prefill kernels, type-specialised decode kernels, compact trunk and 256-token chunk.... |
| `STRATA_INK_GOV_BACKOFF` | flag | `—` | default | cuda-hip | — | [reviewed] 0.2.25 item 6: 0 = after a failed drafting window the governor (--draft-adapt) pauses a fixed 40 plain steps (before 0.2.25); ... |
| `STRATA_INK_HEAD_SCREEN` | flag | `—` | default | cuda-hip | — | INT8-screened exact top-128 of the head (PERF-STEP). Unset: on in the RTX 5090 fast set, off in exact mode; =0/1 forces. _CHECK is a debu... |
| `STRATA_INK_HEAD_SCREEN_CHECK` | flag | `—` | default | cuda-hip | — | INT8-screened exact top-128 of the head (PERF-STEP). Unset: on in the RTX 5090 fast set, off in exact mode; =0/1 forces. _CHECK is a debu... |
| `STRATA_INK_INTELARC` | string | `—` | opt-in | sycl | INTEL_ARC.md:226 | SYCL opt-in for Intel Arc (Alchemist, Battlemage, Core Ultra), off by default; the master switch checks the device and refuses with one l... |
| `STRATA_INK_INTELARC_BF16_SCONV` | flag | `—` | opt-in | sycl | — | Intel Arc Battlemage fast set: 1 keeps the short-conv history in bf16 (off by default on Battlemage: it breaks the speculative tree path)... |
| `STRATA_INK_INTELARC_BMG_FAST` | string | `—` | opt-in | sycl | — | Intel Arc Battlemage: 1 asks for the Arc fast set the way --turbo does (it is refused on Battlemage without it); answers differ slightly ... |
| `STRATA_INK_INTELARC_EXACT` | string | `—` | opt-in | sycl | — | SYCL opt-in for Intel Arc (Alchemist, Battlemage, Core Ultra), off by default; the master switch checks the device and refuses with one l... |
| `STRATA_INK_INTELARC_FP8_KV` | string | `—` | opt-in | sycl | — | Intel Arc Battlemage fast set: 1 stores FP8 K/V for contexts under 16384 too (by default only from 16384 on); answers differ slightly. |
| `STRATA_INK_INTELARC_NO_Q8_UNEMBED` | flag | `—` | rollback | sycl | — | Intel Arc fast set: 1 keeps the LM head in its stored format instead of the Q8_ROW copy (A/B only). |
| `STRATA_INK_IQ4NL_TC` | flag | `—` | rollback | cuda-hip | — | GSQ-RCO IQ-type GGUF experts (GSQ lane): tensor-core prefill kernels, type-specialised decode kernels, compact trunk and 256-token chunk.... |
| `STRATA_INK_IQ_TC` | flag | `—` | rollback | cuda-hip | — | GSQ-RCO IQ-type GGUF experts (GSQ lane): tensor-core prefill kernels, type-specialised decode kernels, compact trunk and 256-token chunk.... |
| `STRATA_INK_IQ_TC_MASK` | int | `0x7` | rollback | cuda-hip | — | GSQ-RCO IQ-type GGUF experts (GSQ lane): tensor-core prefill kernels, type-specialised decode kernels, compact trunk and 256-token chunk.... |
| `STRATA_INK_KEEP_MAPPED_PAGES` | flag | `—` | rollback | cuda-hip | — | strata-inkling GGUF loader (0221 INKCUDA): the pages of a range already copied out of the read-only mapping are given back to the OS; =1 ... |
| `STRATA_INK_KV_FIRST` | flag | `—` | opt-in | cuda-hip | — | Long-context work (PERF-LONGCTX / LCTX): tensor-core split-K decode attention (TC_ATTN, fast only), one-read verify kernel, KV-first plac... |
| `STRATA_INK_KV_FLOOR_MIB` | int | `—` | opt-in | hip | — | strata-inkling HIP, elastic K/V: free memory the card keeps when the K/V takes new chunks, in MiB (0..8192, default 256; the R9700 keeps ... |
| `STRATA_INK_KV_K8V4` | flag | `—` | opt-in | cuda-hip | — | strata-inkling CUDA, elastic K/V (STRATA_INK_ELASTIC_1M): K8V4 K/V type selection. |
| `STRATA_INK_KV_PREALLOC` | flag | `—` | opt-in | cuda-hip | INKLING_KV.md:46 | Opt-in (0.2.24, #6770; also --kv-prealloc): maps the global K/V of the whole context the card holds (at most --max-context) at start-up (... |
| `STRATA_INK_KV_RAM_MB` | int | `0` | opt-in | cuda-hip | — | strata-inkling CUDA, elastic K/V: host RAM cap in MiB for the tier-1 K/V. |
| `STRATA_INK_KV_SSD_DIR` | flag | `—` | opt-in | cuda-hip | — | strata-inkling CUDA, elastic K/V: the directory of the tier-2 SSD file (a private per-user directory by default). |
| `STRATA_INK_KV_VMM` | flag | `—` | rollback | cuda-hip, hip | INKLING_KV.md:50 | Rollback (0.2.24, #6770): =0 takes the global K/V back to the earlier growth (new buffer, copy, free the old one: a card needs one old vi... |
| `STRATA_INK_LANE_PROBE_OLD` | flag | `—` | rollback | cuda-hip | INKLING_KV.md:89 | Rollback (0.2.25): =1 brings back the old cold-expert lane rule of the launch probe (one probe per lane, the CPU lane unless the copy-in ... |
| `STRATA_INK_M1_DNPF` | flag | `—` | opt-in | cuda-hip | — | The M=1 gate+up expert kernel prefetches the expert's down matrix into L2 (PERF-STEP). Off until measured. |
| `STRATA_INK_M5MAX` | flag | `—` | opt-in | metal | — | Metal opt-in for the Apple M5 Max (Apple10, Metal 4, 32+ GPU cores, 64+ GiB), off by default; the master switch checks the real device an... |
| `STRATA_INK_M5MAX_EXACT` | flag | `—` | opt-in | metal | — | Metal opt-in for the Apple M5 Max (Apple10, Metal 4, 32+ GPU cores, 64+ GiB), off by default; the master switch checks the real device an... |
| `STRATA_INK_MAX_PREFILL_CHUNK` | int | `—` | opt-in | hip | — | [reviewed] #7110: N >= 64 sets the HIP dispatch guard's prompt chunk cap by hand (an R9700's 64 CUs read as 32, so it lands in the <= 36 ... |
| `STRATA_INK_MOE_V1` | flag | `—` | rollback | cuda-hip | — | strata-inkling CUDA sm_80..89 (0221 INKSPEED): =1 uses the old SF4 / MX8 expert kernel for batches of 24 or more tokens instead of the ba... |
| `STRATA_INK_NO_B70_DEFAULTS` | flag | `—` | rollback | sycl | — | Intel Arc Battlemage: 1 turns off every B70 default of 0.2.25 (Level Zero V2, the B70 kernel set, 4096-token prompt steps, 2048-entry SWA... |
| `STRATA_INK_NO_B70_KERNELS` | flag | `—` | rollback | sycl | — | Intel Arc Battlemage: 1 goes back to the earlier decode and prompt kernels (A/B and bug hunting). |
| `STRATA_INK_NO_CAND` | flag | `—` | rollback | cuda-hip | — | strata-inkling serve (0221 INKSPEED, #6779): =1 returns the full logit rows to the host sampler instead of the 128 best candidates of eac... |
| `STRATA_INK_NO_DF2_XMX_SCR` | string | `—` | rollback | sycl | — | Intel Arc Battlemage with DFlash 2: 1 turns the XMX int8 candidate screen off. |
| `STRATA_INK_NO_EXACT_XMX` | flag | `—` | rollback | sycl | — | Intel Arc Battlemage exact set: 1 turns the 2-term bf16 XMX matmul for prompt steps off (back to the scalar kernel). |
| `STRATA_INK_NO_EXACT_XMX_ATTN` | flag | `—` | rollback | sycl | — | Intel Arc Battlemage exact set: 1 turns the 2-term XMX FlashAttention for prompt steps off. |
| `STRATA_INK_NO_GGUF_DP4A` | flag | `—` | rollback | sycl | — | Intel Arc Battlemage fast set: 1 turns the Q6_K dp4a decode kernel off. |
| `STRATA_INK_NO_GRAPH_WARMUP` | flag | `—` | rollback | sycl | — | Intel Arc Battlemage with DFlash 2: 1 skips recording the decode graphs at the start of a request (they are recorded on first use instead). |
| `STRATA_INK_NO_PLD` | string | `—` | rollback | sycl | — | Intel Arc Battlemage with DFlash 2: 1 turns the suffix (prompt lookup) drafter off. |
| `STRATA_INK_NO_Q8_XMX` | string | `—` | rollback | sycl | — | Intel Arc Battlemage: 1 turns the Q8_ROW XMX matmul for 4 to 16 tokens off and uses the one-token kernel for every row count (A/B and bug... |
| `STRATA_INK_NO_QUEST` | string | `—` | rollback | sycl | — | Intel Arc Battlemage --turbo: 1 turns the Quest block selection of the global attention off. |
| `STRATA_INK_NO_SG32_MOE` | string | `—` | rollback | sycl | — | Intel Arc Battlemage: 1 turns the sub-group-32 expert decode kernels off. |
| `STRATA_INK_NO_SPEC_TREE` | flag | `—` | rollback | sycl | — | Intel Arc Battlemage with DFlash 2: 1 turns the speculative tree verify off (linear verify only). |
| `STRATA_INK_NO_TURBO_CODA_SF4` | flag | `—` | rollback | sycl | — | Intel Arc Battlemage --turbo: 1 skips the load-time MX8/Q8_0 to SF4 repack of the last four layers' experts (more VRAM, exact weights). |
| `STRATA_INK_NO_XMX_ATTN` | string | `—` | rollback | sycl | — | Intel Arc Battlemage: 1 turns the XMX FlashAttention prompt and decode kernels off. |
| `STRATA_INK_NO_XMX_SPLITK` | string | `—` | rollback | sycl | — | Intel Arc Battlemage: 1 turns the XMX split-K flash decoding kernel off. |
| `STRATA_INK_NUMA` | flag | `—` | opt-in | cuda-hip | — | strata-inkling CUDA hybrid: =1 binds the CPU expert pool to NUMA nodes (Linux); no difference was measured on a 2-socket EPYC, so it stay... |
| `STRATA_INK_OOM_RETRY` | int | `—` | rollback | cuda-hip | — | strata-inkling CUDA start-up (0221 INKCUDA, #6644 #6792): an allocation that does not fit is met by a smaller workspace and then by dropp... |
| `STRATA_INK_PDL` | int | `-1` | default | cuda-hip | — | Programmatic dependent launch of the decode graphs (PERF-STEP). Default on for the RTX 5090 row only; =1 on any sm_90+ card, =0 off every... |
| `STRATA_INK_PF_TILE` | flag | `—` | rollback | cuda-hip | — | strata-inkling CUDA sm_80..89 (0221 PARITY): prefill chunks of 256 tokens or more run the SF4 / MX8 experts with 64 tokens of an expert p... |
| `STRATA_INK_PIC_CACHE_MB` | int | `—` | default | cuda-hip | — | [reviewed] 0.2.25 item 2: cap in MiB of the encoded pictures kept for reuse (default 256, least recently used out first; 0 = none kept, t... |
| `STRATA_INK_PIC_REUSE` | flag | `—` | default | cuda-hip | — | [reviewed] 0.2.25 item 2: 0 = a prompt with pictures is read whole every turn (before 0.2.25); default on: the last prompt's prefix, its ... |
| `STRATA_INK_PIN_GB` | flag | `—` | rollback | cuda-hip | — | strata-inkling CUDA hybrid (0221 INKPLACE, owner decision): the cap in GiB on the pinned host expert arena. Unset: Windows pins up to min... |
| `STRATA_INK_PREFILL_CAP` | int | `—` | opt-in | cuda-hip | — | strata-inkling serve (0221 INKSPEED, #6779): N = most prompt tokens read per step while another request decodes (default 0 = off). Moves ... |
| `STRATA_INK_PREFILL_MIN_SLOT` | int | `—` | rollback | cuda-hip | — | [reviewed] e473dc980a: with many prompts queued, read at least N prompt tokens of a slot per step (the backend's own number, 128 on CUDA,... |
| `STRATA_INK_PROMOTE_ASYNC` | string | `—` | rollback | hip | — | Inkling HIP hybrid engine. Unset (default): a promoted expert is used only after its DMA copy has finished (the engine waits), so which e... |
| `STRATA_INK_Q80_TC` | int | `256` | rollback | cuda-hip | — | strata-inkling CUDA sm_80+ (0221 INKSPEED): Q8_0 experts of a GGUF on the int8 tensor cores from this many tokens (default 256, bit-ident... |
| `STRATA_INK_Q8_0_DENSE` | flag | `—` | rollback | cuda-hip | — | strata-inkling CUDA, one GPU of compute capability 8.6 only (0221 INKSPEED; the int8 GEMM loses at one token on sm_89 and sm_120): a GGUF... |
| `STRATA_INK_R9700` | string | `—` | opt-in | hip | AMD_HIP.md:446, AMD_HIP.md:449 | Master switch of the HIP R9700 kernels (gfx1201, Radeon AI PRO R9700 32 GB; any other GPU refuses cleanly). Unset: the 0.2.23 set (FP8 pr... |
| `STRATA_INK_R9700_ASYNC_CKPT` | string | `—` | opt-in | hip | — | On-GPU top-128 candidate rows of the HIP R9700 (gfx1201). In the default (0.2.23) set it is off at one slot (it cost 1.6 percent of DFlas... |
| `STRATA_INK_R9700_BSPEC_K` | string | `—` | opt-in | hip | — | On-GPU top-128 candidate rows of the HIP R9700 (gfx1201). Off in the default (0.2.23) set, where it cost 1.6 percent of DFlash 2 decode w... |
| `STRATA_INK_R9700_CAND` | flag | `—` | opt-in | hip | AMD_HIP.md:450 | On-GPU top-128 candidate rows of the HIP R9700 (gfx1201). Off in the default (0.2.23) set, where it cost 1.6 percent of DFlash 2 decode w... |
| `STRATA_INK_R9700_CHUNK` | flag | `—` | opt-in | hip | AMD_HIP.md:453 | Prefill chunk of the R9700 kernels. Default set (as 0.2.23): 8192 for one slot, 2048 for 2 to 15, 512 for 16 and more, and at one slot 51... |
| `STRATA_INK_R9700_CODA_SF4` | string | `—` | opt-in | hip | — | Part of the R9700 fast kernel set (HIP, gfx1201): off in the default set, on with --fast-kernels / STRATA_INK_FAST_KERNELS=1 / STRATA_INK... |
| `STRATA_INK_R9700_DF2_FAST` | flag | `—` | opt-in | hip | — | Part of the R9700 fast kernel set (HIP, gfx1201): off in the default set, on with --fast-kernels / STRATA_INK_FAST_KERNELS=1 / STRATA_INK... |
| `STRATA_INK_R9700_EXACT` | string | `—` | opt-in | hip | AMD_HIP.md:450 | On-GPU top-128 candidate rows of the HIP R9700 (gfx1201). Off in the default (0.2.23) set, where it cost 1.6 percent of DFlash 2 decode w... |
| `STRATA_INK_R9700_EXACT_CHUNK` | flag | `—` | opt-in | hip | — | On-GPU top-128 candidate rows of the HIP R9700 (gfx1201). Off in the default (0.2.23) set, where it cost 1.6 percent of DFlash 2 decode w... |
| `STRATA_INK_R9700_FIXED_SWA` | string | `—` | opt-in | hip | — | On-GPU top-128 candidate rows of the HIP R9700 (gfx1201). Off in the default (0.2.23) set, where it cost 1.6 percent of DFlash 2 decode w... |
| `STRATA_INK_R9700_FP8_BLASLT` | int | `—` | opt-in | hip | — | On-GPU top-128 candidate rows of the HIP R9700 (gfx1201). Off in the default (0.2.23) set, where it cost 1.6 percent of DFlash 2 decode w... |
| `STRATA_INK_R9700_FP8_DECODE` | string | `—` | opt-in | hip | — | On-GPU top-128 candidate rows of the HIP R9700 (gfx1201). Off in the default (0.2.23) set, where it cost 1.6 percent of DFlash 2 decode w... |
| `STRATA_INK_R9700_FP8_MOE` | string | `—` | opt-in | hip | — | On-GPU top-128 candidate rows of the HIP R9700 (gfx1201). Off in the default (0.2.23) set, where it cost 1.6 percent of DFlash 2 decode w... |
| `STRATA_INK_R9700_FP8_TAIL` | int | `—` | opt-in | hip | — | On-GPU top-128 candidate rows of the HIP R9700 (gfx1201). Off in the default (0.2.23) set, where it cost 1.6 percent of DFlash 2 decode w... |
| `STRATA_INK_R9700_FP8_TAPS` | flag | `-1` | opt-in | hip | — | On-GPU top-128 candidate rows of the HIP R9700 (gfx1201). Off in the default (0.2.23) set, where it cost 1.6 percent of DFlash 2 decode w... |
| `STRATA_INK_R9700_FP8_TRUNK` | string | `—` | opt-in | hip | — | On-GPU top-128 candidate rows of the HIP R9700 (gfx1201). Off in the default (0.2.23) set, where it cost 1.6 percent of DFlash 2 decode w... |
| `STRATA_INK_R9700_FUSED_ATTN` | string | `—` | opt-in | hip | — | On-GPU top-128 candidate rows of the HIP R9700 (gfx1201). Off in the default (0.2.23) set, where it cost 1.6 percent of DFlash 2 decode w... |
| `STRATA_INK_R9700_GQA4` | string | `—` | opt-in | hip | — | Part of the R9700 fast kernel set (HIP, gfx1201): off in the default set, on with --fast-kernels / STRATA_INK_FAST_KERNELS=1 / STRATA_INK... |
| `STRATA_INK_R9700_GRAPH_WARM` | flag | `—` | opt-in | hip | — | R9700 SQ-20 fast form (HIP, gfx1201): on by default once STRATA_INK_R9700=1 on a verified Radeon AI PRO R9700 32 GB, off with STRATA_INK_... |
| `STRATA_INK_R9700_INT4_SCREEN` | int | `—` | opt-in | hip | — | On-GPU top-128 candidate rows of the HIP R9700 (gfx1201). Off in the default (0.2.23) set, where it cost 1.6 percent of DFlash 2 decode w... |
| `STRATA_INK_R9700_KCOAL_MOE` | string | `—` | opt-in | hip | — | Part of the R9700 fast kernel set (HIP, gfx1201): off in the default set, on with --fast-kernels / STRATA_INK_FAST_KERNELS=1 / STRATA_INK... |
| `STRATA_INK_R9700_NT_MALL` | string | `—` | opt-in | hip | — | On-GPU top-128 candidate rows of the HIP R9700 (gfx1201). Off in the default (0.2.23) set, where it cost 1.6 percent of DFlash 2 decode w... |
| `STRATA_INK_R9700_PREWARM` | string | `—` | opt-in | hip | — | R9700 SQ-20 fast form (HIP, gfx1201): on by default once STRATA_INK_R9700=1 on a verified Radeon AI PRO R9700 32 GB, off with STRATA_INK_... |
| `STRATA_INK_R9700_Q4_SCREEN` | flag | `—` | opt-in | hip | — | Part of the R9700 fast kernel set (HIP, gfx1201): off in the default set, on with --fast-kernels / STRATA_INK_FAST_KERNELS=1 / STRATA_INK... |
| `STRATA_INK_R9700_Q8_TRUNK` | string | `—` | opt-in | hip | — | Part of the R9700 fast kernel set (HIP, gfx1201): off in the default set, on with --fast-kernels / STRATA_INK_FAST_KERNELS=1 / STRATA_INK... |
| `STRATA_INK_R9700_SPEC` | string | `—` | opt-in | hip | — | On-GPU top-128 candidate rows of the HIP R9700 (gfx1201). Off in the default (0.2.23) set, where it cost 1.6 percent of DFlash 2 decode w... |
| `STRATA_INK_R9700_TGRAPH_WARM` | flag | `—` | opt-in | hip | — | R9700 SQ-20 fast form (HIP, gfx1201): on by default once STRATA_INK_R9700=1 on a verified Radeon AI PRO R9700 32 GB, off with STRATA_INK_... |
| `STRATA_INK_R9700_TREE_FP8_MOE` | string | `—` | opt-in | hip | — | On-GPU top-128 candidate rows of the HIP R9700 (gfx1201). Off in the default (0.2.23) set, where it cost 1.6 percent of DFlash 2 decode w... |
| `STRATA_INK_RAM_CAP_MB` | int | `0` | opt-in | cuda-hip | — | strata-inkling CUDA, elastic K/V: explicit host RAM ceiling in MiB for the host-expert and K/V budgets. |
| `STRATA_INK_RTX5060TI` | string | `—` | rollback | cuda | INKLING_SM120.md:33, INKLING_SM120.md:45 | Old name of STRATA_INK_SM120 (RTX 5060 Ti hand-over); the new name wins. =0 is the old path. |
| `STRATA_INK_RTX5060TI_EXACT` | string | `—` | rollback | cuda | INKLING_SM120.md:45 | Old name of STRATA_INK_SM120_EXACT (RTX 5060 Ti hand-over); the new name wins. |
| `STRATA_INK_RTX5090` | string | `—` | rollback | cuda | INKLING_SM120.md:33, INKLING_SM120.md:45 | Old name of STRATA_INK_SM120 (RTX 5090 hand-over); the new name wins. =0 is the old path. |
| `STRATA_INK_RTX5090_EXACT` | string | `—` | rollback | cuda | INKLING_SM120.md:45 | Old name of STRATA_INK_SM120_EXACT (RTX 5090 hand-over); the new name wins. |
| `STRATA_INK_SLOT_CACHE_MIB` | int | `—` | opt-in | cuda-hip | — | #7620: host RAM (MiB) for conversations parked instead of overwritten; same as --slot-cache-mib, off by default |
| `STRATA_INK_SM120` | string | `—` | default | cuda | INKLING_SM120.md:16, INKLING_SM120.md:20, INKLING_SM120.md:33 | RTX 50 (sm_120) fast mode, docs/INKLING_SM120.md. Unset: the default of the card's table row (on for the RTX 5090 and the RTX 5060 Ti 16 ... |
| `STRATA_INK_SM120_BEAM` | int | `—` | opt-in | cuda | — | strata-inkling CUDA, RTX 50 (sm_120) fast mode (docs/INKLING_SM120.md): a tuning number or part of the fast mode; has no effect unless ST... |
| `STRATA_INK_SM120_BSPEC_KD` | int | `3` | opt-in | cuda-hip | — | strata-inkling CUDA, RTX 50 (sm_120) fast mode (docs/INKLING_SM120.md): a tuning number or part of the fast mode; has no effect unless ST... |
| `STRATA_INK_SM120_C64_DRAFT_K` | int | `—` | opt-in | cuda | — | strata-inkling CUDA, RTX 50 (sm_120) fast mode (docs/INKLING_SM120.md): a tuning number or part of the fast mode; has no effect unless ST... |
| `STRATA_INK_SM120_C64_TAIL_MODE` | int | `1` | opt-in | cuda-hip | — | strata-inkling CUDA, RTX 50 (sm_120) fast mode (docs/INKLING_SM120.md): a tuning number or part of the fast mode; has no effect unless ST... |
| `STRATA_INK_SM120_CHAIN2` | flag | `—` | opt-in | cuda-hip | — | strata-inkling CUDA, RTX 50 (sm_120) fast mode (docs/INKLING_SM120.md): a tuning number or part of the fast mode; has no effect unless ST... |
| `STRATA_INK_SM120_CHAIN2_THR` | float | `0.55` | opt-in | cuda-hip | — | strata-inkling CUDA, RTX 50 (sm_120) fast mode (docs/INKLING_SM120.md): a tuning number or part of the fast mode; has no effect unless ST... |
| `STRATA_INK_SM120_CHUNK` | int | `256` | opt-in | cuda-hip | — | strata-inkling CUDA, RTX 50 (sm_120) fast mode (docs/INKLING_SM120.md): a tuning number or part of the fast mode; has no effect unless ST... |
| `STRATA_INK_SM120_EXACT` | string | `—` | opt-in | cuda | INKLING_SM120.md:35 | RTX 50 (sm_120) exact form of the fast mode: only the parts that keep the tokens identical to the old path (RTX 5090: none, exact never c... |
| `STRATA_INK_SM120_M1_TC` | flag | `—` | opt-in | cuda-hip | — | strata-inkling CUDA, RTX 50 (sm_120) fast mode (docs/INKLING_SM120.md): a tuning number or part of the fast mode; has no effect unless ST... |
| `STRATA_INK_SM120_MACRO_BF16` | string | `—` | opt-in | cuda-hip | — | strata-inkling CUDA, RTX 50 (sm_120) fast mode (docs/INKLING_SM120.md): a tuning number or part of the fast mode; has no effect unless ST... |
| `STRATA_INK_SM120_MAX_NODES` | int | `—` | opt-in | cuda | — | strata-inkling CUDA, RTX 50 (sm_120) fast mode (docs/INKLING_SM120.md): a tuning number or part of the fast mode; has no effect unless ST... |
| `STRATA_INK_SM120_MOE_FORCE` | flag | `—` | opt-in | cuda | INKLING_SM120.md:42 | strata-inkling CUDA, RTX 50 (sm_120) fast mode (docs/INKLING_SM120.md): a tuning number or part of the fast mode; has no effect unless ST... |
| `STRATA_INK_SM120_MX8_TO_SF4` | flag | `—` | opt-in | cuda-hip | — | strata-inkling CUDA, RTX 50 (sm_120) fast mode (docs/INKLING_SM120.md): a tuning number or part of the fast mode; has no effect unless ST... |
| `STRATA_INK_SM120_PCIE_SHARE` | string | `—` | opt-in | cuda | — | strata-inkling CUDA, RTX 50 (sm_120) fast mode (docs/INKLING_SM120.md): a tuning number or part of the fast mode; has no effect unless ST... |
| `STRATA_INK_SM120_PF` | int | `128` | rollback | cuda | — | strata-inkling CUDA sm_120 (0221 INKSPEED): L2 prefetch window in bytes per weight row (a multiple of 32) of the FP4 gate/up expert kerne... |
| `STRATA_INK_SM120_PFQ` | flag | `—` | rollback | cuda | — | K256 expert GEMM for prefill (f-prefill, bit-identical). =0 restores the old kernel. |
| `STRATA_INK_SM120_PF_MX8` | int | `0` | opt-in | cuda | — | strata-inkling CUDA sm_120 (0221 INKSPEED): L2 prefetch window of the MX8 gate/up expert kernel (layers 20-23 of a native NVFP4 file such... |
| `STRATA_INK_SM120_PLD` | flag | `—` | opt-in | cuda-hip | — | strata-inkling CUDA, RTX 50 (sm_120) fast mode (docs/INKLING_SM120.md): a tuning number or part of the fast mode; has no effect unless ST... |
| `STRATA_INK_SM120_PLD_MAX_M` | int | `—` | opt-in | cuda | — | strata-inkling CUDA, RTX 50 (sm_120) fast mode (docs/INKLING_SM120.md): a tuning number or part of the fast mode; has no effect unless ST... |
| `STRATA_INK_SM120_SF4_TRUNK` | int | `—` | opt-in | cuda | — | strata-inkling CUDA, RTX 50 (sm_120) fast mode (docs/INKLING_SM120.md): a tuning number or part of the fast mode; has no effect unless ST... |
| `STRATA_INK_SM120_SPEC_COST` | string | `—` | opt-in | cuda | — | strata-inkling CUDA, RTX 50 (sm_120) fast mode (docs/INKLING_SM120.md): a tuning number or part of the fast mode; has no effect unless ST... |
| `STRATA_INK_SM120_SPEC_PLAIN` | string | `—` | opt-in | cuda | — | strata-inkling CUDA, RTX 50 (sm_120) fast mode (docs/INKLING_SM120.md): a tuning number or part of the fast mode; has no effect unless ST... |
| `STRATA_INK_SPLIT` | flag | `—` | rollback | cuda-hip | — | strata-inkling CUDA hybrid (0221 INKPLACE): the cold experts' rows are shared by the CPU pool; =0 gives each expert to one thread (the ol... |
| `STRATA_INK_STRIXHALO` | flag | `—` | opt-in | hip | — | HIP opt-in for the Strix Halo (gfx1151), off by default; the master switch also checks the real card (arch, memory, name) and refuses cle... |
| `STRATA_INK_STRIXHALO_ASYNC_CKPT` | string | `—` | opt-in | hip | — | HIP opt-in for the Strix Halo (gfx1151), off by default; the master switch also checks the real card (arch, memory, name) and refuses cle... |
| `STRATA_INK_STRIXHALO_C64` | string | `—` | opt-in | hip | — | HIP opt-in for the Strix Halo (gfx1151), off by default; the master switch also checks the real card (arch, memory, name) and refuses cle... |
| `STRATA_INK_STRIXHALO_C64_K` | int | `—` | opt-in | hip | — | HIP opt-in for the Strix Halo (gfx1151), off by default; the master switch also checks the real card (arch, memory, name) and refuses cle... |
| `STRATA_INK_STRIXHALO_C64_SPEC` | string | `—` | opt-in | hip | — | HIP opt-in for the Strix Halo (gfx1151), off by default; the master switch also checks the real card (arch, memory, name) and refuses cle... |
| `STRATA_INK_STRIXHALO_CHUNK` | int | `—` | opt-in | hip | — | HIP opt-in for the Strix Halo (gfx1151), off by default; the master switch also checks the real card (arch, memory, name) and refuses cle... |
| `STRATA_INK_STRIXHALO_EXACT` | string | `—` | opt-in | hip | — | HIP opt-in for the Strix Halo (gfx1151), off by default; the master switch also checks the real card (arch, memory, name) and refuses cle... |
| `STRATA_INK_STRIXHALO_FLUSH` | int | `—` | opt-in | hip | — | HIP opt-in for the Strix Halo (gfx1151), off by default; the master switch also checks the real card (arch, memory, name) and refuses cle... |
| `STRATA_INK_STRIXHALO_FP8_KV_C64` | string | `—` | opt-in | hip | — | HIP opt-in for the Strix Halo (gfx1151), off by default; the master switch also checks the real card (arch, memory, name) and refuses cle... |
| `STRATA_INK_STRIXHALO_NT` | flag | `—` | opt-in | hip | — | HIP opt-in for the Strix Halo (gfx1151), off by default; the master switch also checks the real card (arch, memory, name) and refuses cle... |
| `STRATA_INK_STRIXHALO_PASS0_PRUNE` | string | `—` | opt-in | hip | — | HIP opt-in for the Strix Halo (gfx1151), off by default; the master switch also checks the real card (arch, memory, name) and refuses cle... |
| `STRATA_INK_STRIXHALO_PASS0_SURVIVE` | int | `—` | opt-in | hip | — | HIP opt-in for the Strix Halo (gfx1151), off by default; the master switch also checks the real card (arch, memory, name) and refuses cle... |
| `STRATA_INK_STRIXHALO_PF_I8` | string | `—` | opt-in | hip | — | HIP opt-in for the Strix Halo (gfx1151), off by default; the master switch also checks the real card (arch, memory, name) and refuses cle... |
| `STRATA_INK_STRIXHALO_PF_IU4` | string | `—` | opt-in | hip | — | HIP opt-in for the Strix Halo (gfx1151), off by default; the master switch also checks the real card (arch, memory, name) and refuses cle... |
| `STRATA_INK_STRIXHALO_PLD` | string | `—` | opt-in | hip | — | HIP opt-in for the Strix Halo (gfx1151), off by default; the master switch also checks the real card (arch, memory, name) and refuses cle... |
| `STRATA_INK_STRIXHALO_SAMPLED_TREE` | string | `—` | opt-in | hip | — | HIP opt-in for the Strix Halo (gfx1151), off by default; the master switch also checks the real card (arch, memory, name) and refuses cle... |
| `STRATA_INK_STRIXHALO_SCREEN_U4` | string | `—` | opt-in | hip | — | HIP opt-in for the Strix Halo (gfx1151), off by default; the master switch also checks the real card (arch, memory, name) and refuses cle... |
| `STRATA_INK_STRIXHALO_SF4_TAPS` | flag | `—` | opt-in | hip | — | HIP opt-in for the Strix Halo (gfx1151), off by default; the master switch also checks the real card (arch, memory, name) and refuses cle... |
| `STRATA_INK_STRIXHALO_SLAB` | string | `—` | opt-in | hip | — | HIP opt-in for the Strix Halo (gfx1151), off by default; the master switch also checks the real card (arch, memory, name) and refuses cle... |
| `STRATA_INK_STRIXHALO_SWA_FUSED` | flag | `—` | opt-in | hip | — | HIP opt-in for the Strix Halo (gfx1151), off by default; the master switch also checks the real card (arch, memory, name) and refuses cle... |
| `STRATA_INK_STRIXHALO_TREE16` | string | `—` | opt-in | hip | — | HIP opt-in for the Strix Halo (gfx1151), off by default; the master switch also checks the real card (arch, memory, name) and refuses cle... |
| `STRATA_INK_STRIXHALO_TRI_ENGINE` | string | `—` | opt-in | hip | — | HIP opt-in for the Strix Halo (gfx1151), off by default; the master switch also checks the real card (arch, memory, name) and refuses cle... |
| `STRATA_INK_STRIXHALO_TRUNK_Q8` | string | `—` | opt-in | hip | — | HIP opt-in for the Strix Halo (gfx1151), off by default; the master switch also checks the real card (arch, memory, name) and refuses cle... |
| `STRATA_INK_STRIXHALO_TURBO` | string | `—` | opt-in | hip | — | HIP opt-in for the Strix Halo (gfx1151), off by default; the master switch also checks the real card (arch, memory, name) and refuses cle... |
| `STRATA_INK_STRIXHALO_ZEN5` | string | `—` | opt-in | hip | — | HIP opt-in for the Strix Halo (gfx1151), off by default; the master switch also checks the real card (arch, memory, name) and refuses cle... |
| `STRATA_INK_TAIL_SKIP` | flag | `—` | opt-in | cuda-hip, sycl | INKLING_TURBO.md:15, INKLING_TURBO.md:16, INKLING_TURBO.md:18 | Opt-in router tail skip (TAILSKIP): off, turbo or turbo-max; --turbo / --turbo-max set it. Answers differ slightly. No effect on the RTX ... |
| `STRATA_INK_TC_ATTN_DEFAULT` | flag | `—` | rollback | cuda-hip | INKLING_SM120.md:40 | strata-inkling CUDA (0.2.26): the tensor-core split-K attention runs by default for the one-token decode step of an FP8 K/V of 65536 posi... |
| `STRATA_INK_TC_ATTN_DEPTH` | flag | `—` | opt-in | cuda-hip | INKLING_SM120.md:40 | Long-context work (PERF-LONGCTX / LCTX): tensor-core split-K decode attention (TC_ATTN, fast only), one-read verify kernel, KV-first plac... |
| `STRATA_INK_TC_ATTN_KV8` | flag | `—` | opt-in | cuda-hip | INKLING_SM120.md:40 | strata-inkling CUDA (0.2.25): run the tensor-core split-K attention also for K8V8 / K8V4 K/V (the old kernel otherwise). |
| `STRATA_INK_TC_ATTN_MIN_CTX` | int | `0` | default | cuda-hip | — | strata-inkling CUDA (0.2.25): below this K/V capacity (allocated global positions) the old attention kernel keeps the global visits (defa... |
| `STRATA_INK_TC_ATTN_NBUF` | flag | `—` | opt-in | cuda-hip | INKLING_SM120.md:40 | Long-context work (PERF-LONGCTX / LCTX): tensor-core split-K decode attention (TC_ATTN, fast only), one-read verify kernel, KV-first plac... |
| `STRATA_INK_TC_ATTN_SPLITS` | int | `—` | opt-in | cuda-hip | — | Long-context work (PERF-LONGCTX / LCTX): tensor-core split-K decode attention (TC_ATTN, fast only), one-read verify kernel, KV-first plac... |
| `STRATA_INK_TIER` | flag | `—` | rollback | cuda-hip | — | strata-inkling CUDA hybrid (0221 INKPLACE): an adaptive hot-expert tier that keeps the experts the routing asks for in the card; =0 keeps... |
| `STRATA_INK_TOPUP_MAXB` | int | `256` | opt-in | hip | — | [reviewed] #7009: the largest prefill chunk (rows, default 256, at least 64) that STRATA_INK_TOPUP_MOE=1 sends to the 8-wave int8 grouped... |
| `STRATA_INK_TOPUP_MOE` | int | `—` | opt-in | hip | — | [reviewed] #7009: 1 = prefill chunks of 64..TOPUP_MAXB rows use the 8-wave int8 grouped-MoE kernels (author: bit-identical to the BM=128 ... |
| `STRATA_INK_VERIFY_SHARED_KV` | flag | `—` | opt-in | cuda-hip | — | Long-context work (PERF-LONGCTX / LCTX): tensor-core split-K decode attention (TC_ATTN, fast only), one-read verify kernel, KV-first plac... |
| `STRATA_INK_VERIFY_SHARED_ROWS` | int | `8` | opt-in | cuda-hip | — | Long-context work (PERF-LONGCTX / LCTX): tensor-core split-K decode attention (TC_ATTN, fast only), one-read verify kernel, KV-first plac... |
| `STRATA_INK_VISION_READER` | flag | `—` | default | cuda-hip | — | Picture reader of an Inkling model: auto (the 24 GB rule: CPU reader under 24 GB, the card's from 24 GB), gpu or cpu. --vision-reader win... |
| `STRATA_INK_VRAM_GUARD` | flag | `—` | rollback | cuda-hip | INKLING_KV.md:63 | strata-inkling, elastic expert pool (0.2.25): live VRAM pressure guard (platform/vram_guard): sheds experts when other programs take memo... |
| `STRATA_INK_VRAM_HIGH_MIB` | flag | `—` | default | cuda-hip | — | VRAM guard: headroom above which shed experts may come back (128..8192 MiB, default 512). |
| `STRATA_INK_VRAM_LOW_MIB` | flag | `—` | default | cuda-hip | INKLING_KV.md:65 | VRAM guard: headroom below which experts are shed (64..4096 MiB, default 192). |
| `STRATA_INTEL_GEN` | flag | `—` | opt-in | sycl | INTEL.md:305, INTEL.md:532 | SYCL header environment switch scanned from engine/sycl/include. |
| `STRATA_IO_PF_AHEAD` | int | `—` | opt-in | cuda-hip | DETAILS.md:319 | [auto] documented for users (docs/DETAILS.md:291) |
| `STRATA_IO_PF_GATE` | int | `—` | opt-in | cuda-hip | DETAILS.md:320, release-notes-0.2.0.md:60 | [auto] documented for users (docs/DETAILS.md:292), 1 more |
| `STRATA_IO_PF_GATE_LO` | float | `0` | opt-in | cuda-hip | DETAILS.md:320 | [auto] documented for users (docs/DETAILS.md:292) |
| `STRATA_IO_PF_GATE_USEFUL` | float | `—` | opt-in | cuda-hip | DETAILS.md:320 | [auto] documented for users (docs/DETAILS.md:292) |
| `STRATA_IO_PF_STAGE` | int | `—` | opt-in | cuda-hip | DETAILS.md:319, DETAILS.md:1789, README.md:92 | [reviewed] "measured +25% on an RTX 3060 under a 32 GB limit" but slower elsewhere; documented opt-in. [release-v0.1.40.2.md:22] |
| `STRATA_IO_PF_THREADS` | int | `0` | opt-in | cuda-hip | DETAILS.md:319 | [auto] documented for users (docs/DETAILS.md:291) |
| `STRATA_IO_PREFETCH` | flag | `—` | opt-in | cuda-hip | BATCHING.md:316, DETAILS.md:319, DETAILS.md:326 | [auto] documented for users (docs/BATCHING.md:254), 6 more |
| `STRATA_IO_PREFETCH_DEPTH` | int | `—` | opt-in | cuda-hip | DETAILS.md:319 | [auto] documented for users (docs/DETAILS.md:291) |
| `STRATA_IO_THREADS` | int | `—` | default | cuda-hip, sycl | AMD_HIP.md:314, AMD_HIP_PERFORMANCE.md:22, README.md:68 | [reviewed] Queue depth tuning knob; larger values give no gain. [split145/v1/docs/INTEL.md:290] |
| `STRATA_IQ3S_GATHER` | flag | `—` | opt-in | cuda-hip | — | Opt-in AVX2 gather LUT path for IQ3_S/IQ3_XXS CPU matvec (#10404). |
| `STRATA_IQ3S_MT1` | flag | `—` | opt-in | cpu | DETAILS.md:1334 | [reviewed] Listed among speed opt-in switches in 0.1.40 notes. [release-v0.1.40.md:64] |
| `STRATA_IQ3S_WIDE` | int | `—` | opt-in | sycl | INTEL.md:543 | [auto] documented for users (docs/INTEL.md:399) |
| `STRATA_IQ3_SH9` | int | `—` | opt-in | cuda-hip | — | Opt-in 0-ULP 9th-route Q8_0 shared-expert fusion and NT=512 GU + 8-lane sub-warp Down for IQ3_S(21), IQ3_XXS(18), IQ2_S(22), and IQ4_XS(2... |
| `STRATA_IQ4XS512_MIN` | int | `1` | default | cpu | — | [auto] tunable with a built-in default 1 (src/kernels/cpu/native_expert.cpp:519) |
| `STRATA_IQ512_DOWN` | int | `0` | opt-in | cpu | — | Added via consolidated community Qwen4 PR stack. |
| `STRATA_IQ512_DOWN_MIN` | int | `2` | opt-in | cpu | — | Added via consolidated community Qwen4 PR stack. |
| `STRATA_IQ512_FUSED_MAX` | int | `0` | opt-in | cpu | — | [reviewed] "REJECT as a default; opt-in kept"; code says OPT-IN (N). [round0216/RESULTS-CPU.md:106] |
| `STRATA_IQ_DECODE_FAST` | flag | `—` | opt-in | sycl | INTEL.md:705 | Opt-in (=1), off by default: bitwise-equal packed lookup/sign IQ table decode in grouped expert decode (engine/sycl/src/kernels/cuda/iq_k... |
| `STRATA_IQ_DECODE_FAST_FMTS` | flag | `—` | opt-in | sycl | INTEL.md:705 | Opt-in comma-separated GGUF format filter for STRATA_IQ_DECODE_FAST=1 (engine/sycl/src/kernels/cuda/iq_kernels.dp.cpp, #2802). |
| `STRATA_IQ_MT_MIN` | flag | `2` | rollback | cpu, cuda-hip | BATCHING.md:670, BATCHING.md:801, DETAILS.md:405 | [reviewed] PR #1818 "makes STRATA_IQ_MT_MIN=1 behaviour the DEFAULT"; variable keeps old rounding. [sweep-1011.md:59] |
| `STRATA_IQ_PREFETCH` | int | `2048` | default | cpu | README.md:29, README.md:56 | [auto] tunable with a built-in default 2048 (src/kernels/cpu/iq_avx1.cpp:138) |
| `STRATA_IQ_STAGE_GRID` | flag | `—` | opt-in | cuda-hip, sycl | GYRO.md:94, release-notes-0.2.2.md:9, release-notes-0.2.2.md:36 | [auto] documented for users (docs/GYRO.md:103), 2 more |
| `STRATA_IQ_STAGE_TABLES` | flag | `—` | opt-in | cuda-hip | OLDER_GPUS.md:137, OLDER_GPUS.md:167 | [auto] documented for users (docs/OLDER_GPUS.md:136), 1 more |
| `STRATA_IQ_SUB64` | flag | `—` | opt-in | cuda-hip | — | CUDA-only opt-in sub-64 IQ kernel path (excluded on HIP). |
| `STRATA_K256_CPASYNC` | flag | `—` | default | cuda-hip | — | Default-on on sm_80+ via nv_defaults: coalesced cp.async SMEM dense K256 kernel (PR #9293). |
| `STRATA_KEEP_MAPPING` | flag | `—` | rollback | cuda-hip | — | [auto] on unless set to 0 (src/program/generate.cpp:10526); rollback wording at release-v0.1.43.md:25; name first appears in v0.1.41 |
| `STRATA_KQ256_ZEN3` | flag | `—` | opt-in | cpu | — | Added via consolidated community Qwen4 PR stack. |
| `STRATA_KQP_AMD_BATCH` | string | `—` | opt-in | cuda-hip | — | opt-in GSQ-RCO k-quants parallel / scalar optimization switch (off by default) |
| `STRATA_KQP_AMD_DEC` | string | `—` | opt-in | cuda-hip | — | opt-in GSQ-RCO k-quants parallel / scalar optimization switch (off by default) |
| `STRATA_KQP_AMD_HEAD` | string | `—` | opt-in | cuda-hip | — | opt-in GSQ-RCO k-quants parallel / scalar optimization switch (off by default) |
| `STRATA_KQP_AMD_PF` | string | `—` | opt-in | cuda-hip | — | opt-in GSQ-RCO k-quants parallel / scalar optimization switch (off by default) |
| `STRATA_KQP_AMD_PF_MODE` | flag | `—` | opt-in | cuda-hip | — | opt-in GSQ-RCO k-quants parallel / scalar optimization switch (off by default) |
| `STRATA_KQP_AMD_SAMPLER` | string | `—` | opt-in | cuda-hip | — | opt-in GSQ-RCO k-quants parallel / scalar optimization switch (off by default) |
| `STRATA_KQP_AMD_WIN_CAP` | int | `0` | opt-in | cuda-hip | — | opt-in GSQ-RCO k-quants parallel / scalar optimization switch (off by default) |
| `STRATA_KQP_AMD_WMMA_DENSE` | string | `—` | opt-in | cuda-hip | — |  |
| `STRATA_KQP_AMD_WMMA_MOE` | string | `—` | opt-in | cuda-hip | — |  |
| `STRATA_KQP_AMD_WMMA_MOE_MIN` | int | `4` | opt-in | cuda-hip | — |  |
| `STRATA_KQP_B70` | flag | `—` | rollback | sycl | — | fixed in engine packages marked kqp_fix (0.2.34 X5); experimental on older packages: with the draft layer on, the engine stops at the fir... |
| `STRATA_KQP_B70_BATCH_SFX` | int | `—` | opt-in | sycl | — |  |
| `STRATA_KQP_B70_BURST_ADMIT` | flag | `—` | opt-in | sycl | — | SYCL B70 burst co-read admission. Off unless set explicitly (owner 2026-12-17); it no longer follows STRATA_KQP_B70=1: with it on, 2+ BGE... |
| `STRATA_KQP_B70_COREAD` | int | `—` | opt-in | sycl | — |  |
| `STRATA_KQP_B70_EXACT` | flag | `—` | opt-in | sycl | — | fixed in engine packages marked kqp_fix (0.2.34 X5); experimental on older packages: with the draft layer on, the engine stops at the fir... |
| `STRATA_KQP_B70_XMX_DENSE` | int | `—` | opt-in | sycl | — |  |
| `STRATA_KQP_B70_XMX_MOE` | int | `—` | opt-in | sycl | — |  |
| `STRATA_KQP_B70_XMX_MOE_MIN_G` | int | `32` | opt-in | sycl | — |  |
| `STRATA_KQP_BUCKET_GRAPH` | flag | `—` | opt-in | cuda-hip | — |  |
| `STRATA_KQP_COALESCE_BGEN` | flag | `—` | opt-in | cuda-hip | — |  |
| `STRATA_KQP_COALESCE_MAX_TOKS` | int | `—` | opt-in | cuda-hip | — |  |
| `STRATA_KQP_CUDA` | string | `—` | rollback | cuda-hip | — | On by default together with STRATA_KQP_PARALLEL=1 on the same NVIDIA starts (serve/kqp_default.py): from 0.2.34 X5 the K-quant GGUF tiers... |
| `STRATA_KQP_CUDA_EXACT` | string | `—` | opt-in | cuda-hip | — | Force exact-answer mode when STRATA_KQP_CUDA=1 (default when enabled; guarantees greedy parity). |
| `STRATA_KQP_CUDA_FAST` | string | `—` | opt-in | cuda-hip | — | Allow optional lossy fast-mode experiments when STRATA_KQP_CUDA=1 and STRATA_KQP_CUDA_EXACT is unset. |
| `STRATA_KQP_METAL` | flag | `—` | default | cuda-hip, metal | — | On by default for a Qwen4 start on the Metal engine of a Mac (the Control sets STRATA_KQP_METAL=1; the engine itself reads it as off unle... |
| `STRATA_KQP_METAL_EXACT` | flag | `—` | opt-in | cuda-hip | — | Exact parity companion for STRATA_KQP_METAL; OFF by default |
| `STRATA_KQP_METAL_HPREP` | flag | `—` | opt-in | metal | — | Diagnostic override for moe_hprep inside STRATA_KQP_METAL=1 (0 disables moe_hprep for A/B ablation) |
| `STRATA_KQP_MTP_RING` | string | `—` | opt-in | cuda-hip | — |  |
| `STRATA_KQP_PARALLEL` | string | `—` | rollback | cuda-hip | — | fixed in engine packages marked kqp_fix (0.2.34 X5); experimental on older packages: can stop the engine when many parallel chats finish ... |
| `STRATA_KQP_PARALLEL_DF2_LEASE` | string | `—` | opt-in | cuda-hip | — | opt-in GSQ-RCO k-quants parallel / scalar optimization switch (off by default) |
| `STRATA_KQP_PARALLEL_EXACT` | string | `—` | opt-in | cuda-hip | — | fixed in engine packages marked kqp_fix (0.2.34 X5); experimental on older packages: can stop the engine when many parallel chats finish ... |
| `STRATA_KQP_PARALLEL_FAST` | string | `—` | opt-in | cuda-hip | — | opt-in GSQ-RCO k-quants parallel / scalar optimization switch (off by default) |
| `STRATA_KQP_PARALLEL_GDN_R2` | string | `—` | opt-in | cuda-hip | — | opt-in GSQ-RCO k-quants parallel / scalar optimization switch (off by default) |
| `STRATA_KQP_PARALLEL_KV` | flag | `—` | opt-in | cuda-hip | — | opt-in GSQ-RCO k-quants parallel / scalar optimization switch (off by default) |
| `STRATA_KQP_PARALLEL_MOE` | string | `—` | opt-in | cuda-hip | — | opt-in GSQ-RCO k-quants parallel / scalar optimization switch (off by default) |
| `STRATA_KQP_PARALLEL_MOE_TC_MIN` | flag | `—` | opt-in | cuda-hip | — | opt-in GSQ-RCO k-quants parallel / scalar optimization switch (off by default) |
| `STRATA_KQP_R9700` | string | `—` | opt-in | cuda-hip | — | experimental: off by default in 0.2.34 (the release checks for this card did not pass); a switch you turn on. Opt-in K-quant parallel pat... |
| `STRATA_KQP_R9700_EXACT` | flag | `—` | opt-in | cuda-hip | — | experimental: off by default in 0.2.34 (the release checks for this card did not pass); a switch you turn on. Exact mode of STRATA_KQP_R9... |
| `STRATA_KQP_SPEC_BATCH` | flag | `—` | opt-in | cuda-hip | — |  |
| `STRATA_KQP_SPILL` | string | `—` | opt-in | cuda-hip | — | Opt-in consumer 8 GB / 16 GB VRAM spill optimization (calibrated STRP auto-upgrade, hot-set pinning, extended fast adapt, batch PcieAuto,... |
| `STRATA_KQP_SPILL_EXACT` | flag | `—` | opt-in | cuda-hip | — | Exact all-GPU parity companion for STRATA_KQP_SPILL (forces pcie_frac=1.0, 0% CPU rounding); OFF by default |
| `STRATA_KQP_SPILL_PROFILE` | flag | `—` | opt-in | cuda-hip | — | Optional explicit path to calibrated STRP profile (qwen4_strp_ranks.bin) for STRATA_KQP_SPILL=1 |
| `STRATA_KQP_STRIX` | flag | `—` | opt-in | cuda-hip | — | opt-in GSQ-RCO k-quants parallel / scalar optimization switch (off by default) |
| `STRATA_KQP_STRIX_EXACT` | string | `—` | opt-in | cuda-hip | — | opt-in GSQ-RCO k-quants parallel / scalar optimization switch (off by default) |
| `STRATA_KVA` | flag | `—` | opt-in | cuda-hip | KVA.md:10, KVA.md:12, KVA.md:30 | [auto] offered as a user switch (strata_control/speed_switches.py:40) |
| `STRATA_KVA_ANY_MODEL` | flag | `—` | opt-in | cuda-hip | KVA.md:50, KVA.md:111 | [auto] documented for users (docs/KVA.md:50), 1 more |
| `STRATA_KVA_CAPTURE` | flag | `—` | opt-in | cuda-hip | KVA.md:119, KVA.md:161, KVA.md:172 | [auto] documented for users (docs/KVA.md:119), 2 more |
| `STRATA_KVA_CAPTURE_FP32` | flag | `—` | opt-in | cuda-hip | KVA.md:120, KVA.md:172 | [auto] documented for users (docs/KVA.md:120), 1 more |
| `STRATA_KVA_GDN_NORM` | int | `—` | opt-in | cuda-hip | KVA.md:122 | [auto] documented for users (docs/KVA.md:122) |
| `STRATA_KVA_MIN_PROMPT` | int | `4096` | opt-in | cuda-hip | KVA.md:53, KVA.md:114 | [auto] documented for users (docs/KVA.md:53), 1 more |
| `STRATA_KVA_MODE` | flag | `—` | opt-in | cuda-hip | KVA.md:118 | [auto] documented for users (docs/KVA.md:118) |
| `STRATA_KVA_ONLY` | flag | `—` | opt-in | cuda-hip | KVA.md:117 | [auto] documented for users (docs/KVA.md:117) |
| `STRATA_KVA_ORACLE` | flag | `—` | opt-in | cuda-hip | KVA.md:121, KVA.md:161, KVA.md:177 | [auto] documented for users (docs/KVA.md:121), 2 more |
| `STRATA_KVA_SKIP` | flag | `—` | opt-in | cuda-hip | KVA.md:116 | [reviewed] Documented moe mode of KV approximation, opt-in. [docs/KVA.md:116] |
| `STRATA_KVA_SPLIT` | int | `kKvaSplitDefault` | default | cuda-hip | KVA.md:14, KVA.md:112 | [reviewed] Documented default 36; tunes first approximated layer. [docs/KVA.md:112] |
| `STRATA_KVA_SUFFIX` | int | `0` | opt-in | cuda-hip | KVA.md:14, KVA.md:62, KVA.md:113 | [auto] documented for users (docs/KVA.md:14), 2 more |
| `STRATA_KV_AUTO_RESIDENT` | string | `—` | rollback | cuda-hip, sycl | — | [fx-amd-perf] =0 keeps the whole K/V on the card on a HIP card whose K/V cannot grow (RDNA2, Linux): by default, when the whole K/V of --... |
| `STRATA_KV_GROW` | flag | `—` | opt-in | cuda-hip, sycl | DETAILS.md:254 | [reviewed] Documented user flag --kv-grow / STRATA_KV_GROW=1. [docs/DETAILS.md:237] |
| `STRATA_KV_GROW_HOLD` | int | `0` | opt-in | cuda-hip | — | [checked] opt-in: keeps the K/V as long as the longest parked conversation; default trims to the request as 0.1.40 (src/program/generate.... |
| `STRATA_KV_GROW_INIT` | int | `16384` | default | cuda-hip, sycl | — | [auto] tunable with a built-in default 16384 (src/program/generate.cpp:6689) |
| `STRATA_KV_HOST_DMA` | flag | `—` | rollback | cuda, cuda-hip, hip, sycl | TROUBLESHOOTING.md:341 | [11-14] CUDA: on by default (include/strata/core/kv_host_dma.hpp kv_host_dma_on): on a streamed layer (--kv-resident) the prompt's new K/... |
| `STRATA_KV_HOST_LAZY` | flag | `—` | opt-in | cuda-hip | — | [checked] opt-in (Linux): reserves streamed KV host copy via mmap and pins pages in steps as context grows (src/core/layer.cpp, include/s... |
| `STRATA_KV_HOST_REGISTER` | flag | `—` | opt-in | cuda-hip | DETAILS.md:256, DETAILS.md:1587 | [reviewed] Documented override of pinning order (WSL2 auto-detected). [phaseA-tests/split145/v1/docs/DETAILS.md:86] |
| `STRATA_KV_HOST_SHRINK` | flag | `—` | opt-in | cuda-hip | — | [checked] opt-in (Linux, requires STRATA_KV_HOST_LAZY=1): unregisters and remaps host KV pages past a shorter conversation via MAP_FIXED ... |
| `STRATA_KV_PREFETCH` | int | `—` | opt-in | cuda-hip, hip, sycl | KV_PREFETCH.md:15, README.md:108, README.md:1 | [reviewed] Listed as opt-in speed switch, "4-5% slower on our 5070, so off"; documented to users. [release-v0.1.40.md:64] |
| `STRATA_KV_ROT` | flag | `—` | opt-in | cuda-hip, sycl | DETAILS.md:984, SPLIT_SERVE.md:159, SPLIT_SERVE.md:187 | [auto] documented for users (docs/DETAILS.md:798), 2 more |
| `STRATA_KV_STREAM_FAST` | int | `—` | opt-in | cuda-hip | — | [checked] opt-in (CUDA/HIP): zero-spill templated kv_stream copy + 128-bit int4 vectorized page resolve for streamed host KV (engine/src/... |
| `STRATA_KV_WIDE_HOST` | flag | `—` | default | sycl | — | [auto] on unless set to 0 (sycl/src/prefill/kernels.dp.cpp:2175) |
| `STRATA_L2_PF` | int | `0` | default | cuda-hip | — | L2 prefetch of the next layer's dense weights while the window waits for CPU experts; on for compute capability 12.0 cards, off elsewhere... |
| `STRATA_L32_ADAPT` | flag | `—` | default | cuda-hip | — | adaptive expert tier: on where the RAM tier is read in place (the Windows iGPU); =0 / =1 overrides. Measured on one machine (Strix) and o... |
| `STRATA_L32_BIGSLOTS` | flag | `—` | rollback | cuda-hip | — | =0: one slot size (the largest slab) for every expert instead of the planner's two sizes |
| `STRATA_L32_BUFFERED` | flag | `—` | rollback | cuda-hip | — | =1: the experts section is read with the buffered reader; the Windows default is unbuffered reads (FILE_FLAG_NO_BUFFERING) |
| `STRATA_L32_GATE_ROWS` | flag | `—` | rollback | cuda-hip | — | =0: the router gate of prefill chunks uses the one-row float GEMV again (the row-blocked version is bit-identical, 4 rows per warp) |
| `STRATA_L32_KDA_SEQ` | int | `—` | opt-in | sycl | — | SYCL: KDA chunk scan mode. Default 0 = the validated one-column-per-lane scan; 4 / 8 = the scan split over the value columns (about 13x f... |
| `STRATA_L32_KDA_SEQ2` | int | `0` | default | cuda-hip | — | the two-threads-per-column KDA chunk walk: on by default on AMD (the one-thread form spills), off elsewhere; =0 / =1 forces it |
| `STRATA_L32_LAZY_KV` | flag | `—` | rollback | cuda-hip | — | =0: the latent KV cache is reserved for the whole context up front again (tier B / C reserve min(ctx, 16384) rows and grow with the conve... |
| `STRATA_L32_MLA_EXPANDED` | flag | `—` | rollback | cuda-hip | — | =0: the expanded-form MLA is not the default of prefill chunks of 1024+ tokens on NVIDIA sm_80+ (the absorbed form again, as before 0.2.2... |
| `STRATA_L32_MLA_EXP_MODE` | int | `-1` | rollback | sycl | — | SYCL expanded-form MLA prefill kernel: 0 = never available (absorbed form), 1 = force its plain-loop mode on a device without XMX (tests)... |
| `STRATA_L32_MLA_FD_ORIG` | flag | `—` | rollback | sycl | — | SYCL MLA decode attention: set = the original per-head kernel instead of the flash-decoding kernel (A/B). |
| `STRATA_L32_MTP_FLOOR` | flag | `—` | rollback | cuda-hip | — | =0: the MTP cost model does not floor a row in between at the line of the rows that still miss (the default does) |
| `STRATA_L32_MTP_GROUPED` | flag | `—` | rollback | cuda-hip | — | =0: the MTP layer's 2 / 3-bit experts use the per-pair kernels in prefill chunks again (default: grouped tensor-core tiles on CUDA; HIP a... |
| `STRATA_L32_MTP_ONLINE` | flag | `—` | opt-in | cuda-hip | — | =1: the MTP cost table is measured online; off by default (1.2 to 1.4 percent worse in the R9700 ABAB) |
| `STRATA_L32_MTP_PLAIN` | flag | `—` | rollback | cuda-hip | — | =0: the MTP controller's plain-step option is off (default on) |
| `STRATA_L32_MTP_POOL` | flag | `—` | rollback | cuda-hip | — | =0: the MTP sidecar's experts stay a resident block on the card instead of going through the expert pool |
| `STRATA_L32_PF_VERIFY` | int | `—` | rollback | cuda-hip | — | experts per layer prefetched for a speculative (MTP) verify batch of 2..16 tokens, up to 64; default 4 on CUDA (RTX 5090: 116.8 -> 121.4 ... |
| `STRATA_L32_PRELOAD` | flag | `—` | rollback | cuda-hip | — | =1 forces and =0 forbids the preload of the RAM pool at the start; otherwise the plan's pool mode decides |
| `STRATA_L32_SEGMENTED` | flag | `—` | opt-in | cuda-hip | — | =1: the experts section is allocated on the card in chunks (1 GiB down to 16 MiB pieces) instead of one block |
| `STRATA_L32_SKIP_TAU` | float | `—` | opt-in | cuda-hip | — | experiment, NOT exact: drop a decode / verify token's routed experts whose share of its routing weight is below this value (the top exper... |
| `STRATA_L32_SPAN_HINT` | int | `—` | rollback | cuda-hip | — | =0 turns the span hint off |
| `STRATA_L32_SPEC_SPAN` | flag | `—` | rollback | cuda-hip | — | =0: speculative (MTP) requests prefill through the per-chunk loop again (default with a tier store: layer-major spans, the MTP layer's ca... |
| `STRATA_L32_TIER_GROUPED_OFF` | flag | `—` | rollback | cuda-hip | — | set (any value): the tiers use the per-pair routed-expert kernels again (the grouped tensor-core experts are the tier default since 0.2.2... |
| `STRATA_L32_W2_PACK` | int | `-1` | rollback | cuda-hip | — | the packed AMD gfx12 trunk GEMM, default on, bit-identical; 0 turns it off |
| `STRATA_L3_PF` | flag | `—` | opt-in | cuda-hip | DETAILS.md:1320, DETAILS.md:1752, README.md:135 | PR #6550: next-layer CPU expert L3 prefetch while GPU runs attention/dense |
| `STRATA_L3_PF_TOP` | int | `—` | opt-in | cuda-hip | DETAILS.md:1320 | PR #6550: number of top predicted CPU experts to L3-prefetch per layer |
| `STRATA_LAUNCH_CPUS` | flag | `—` | opt-in | cuda-hip | — | Opt-in CPU list or ranges for pinning host graph launch threads. |
| `STRATA_LAUNCH_PERSIST` | flag | `—` | opt-in | cuda-hip | — | Added via consolidated community Qwen4 PR stack. |
| `STRATA_LAUNCH_SPIN_US` | int | `0` | opt-in | cuda-hip | — | Added via consolidated community Qwen4 PR stack. |
| `STRATA_LAUNCH_YIELD` | flag | `—` | opt-in | cuda-hip | — | Added via consolidated community Qwen4 PR stack. |
| `STRATA_LEND_MIRROR` | string | `—` | opt-in | sycl | INTEL.md:285, INTEL.md:514, INTEL.md:536 | [auto] documented for users (docs/INTEL.md:206), 1 more |
| `STRATA_LFUSE` | flag | `—` | default | cuda, cuda-hip, sycl | DETAILS.md:1580, NVIDIA_V100.md:57, QWEN4_35B.md:483 | [auto] on by default for some GPU architectures only (gfx1151 src/core/arch_defaults.cpp:84=1); opt-in elsewhere; the variable overrides it |
| `STRATA_LFUSE_GATE` | flag | `—` | default | cuda-hip, sycl | — | [auto] on unless set to 0 (src/core/verify.cpp:178) |
| `STRATA_LFUSE_PAIR` | flag | `—` | default | cuda-hip, sycl | INTEL.md:36 | [auto] on unless set to 0 (src/core/verify.cpp:179) |
| `STRATA_LM_HIP` | flag | `—` | opt-in | hip | — | [reviewed] Commit "STRATA_LM_HIP opt-in"; no verdict against it. [notes-029-par-a.md:3] |
| `STRATA_LM_PREFETCH` | flag | `—` | default | cuda-hip | — | [auto] on unless set to 0 (src/prefill/prefill.cpp:6999) |
| `STRATA_LOGITS_DUMP` | flag | `—` | opt-in | cuda-hip, sycl | DETERMINISTIC.md:31, KVA.md:123, KVA.md:145 | [auto] documented for users (docs/KVA.md:123), 1 more |
| `STRATA_LOGPOS_TOPK` | int | `0` | opt-in | cuda-hip, sycl | QUANTS.md:60, UNSLOTH_Q4.md:198, UNSLOTH_Q4.md:223 | [auto] documented for users (docs/QUANTS.md:62), 2 more |
| `STRATA_LOOKAHEAD` | int | `—` | default | cuda-hip, sycl | DETAILS.md:327, UNSLOTH_Q4.md:231, README.md:105 | [reviewed] Documented prefetch lookahead, tunable; auto-off when all experts resident. [docs/DETAILS.md:297] |
| `STRATA_LOOKAHEAD_K` | int | `10` | default | cuda-hip, sycl | DETAILS.md:319, UNSLOTH_Q4.md:231 | [auto] described as on by default (docs/UNSLOTH_Q4.md:201) |
| `STRATA_LOOKUP_MAX_T` | flag | `—` | rollback | cuda-hip | DETAILS.md:1330 | The engine's default of --lookup-max-t is 12 in the 8-row build for a single serve chat (suffix draft on, --spec 2 or more); STRATA_LOOKU... |
| `STRATA_LOOP_VHEAD_ORDER` | flag | `—` | rollback | cuda-hip | LOOPED_ADAPTER.md:70 | Set to `asis` to roll back Loop adapter V-head ordering. |
| `STRATA_MEGAKERNEL` | int | `—` | opt-in | cuda-hip | — | opt-in fused verify megakernel switch in engine/src/core/verify.cpp:383 |
| `STRATA_MEMORY_LIMIT_MIB` | flag | `—` | opt-in | cuda-hip | DETAILS.md:910 | [reviewed] User memory limit override. [phaseA-tests/_issues_dump/digest-4.md:175] |
| `STRATA_MEM_CREDIT_INACTIVE` | string | `—` | rollback | cuda-hip | — | [reviewed] under a container memory limit the memory guard and the expert arena's RAM check credit active and inactive file cache minus t... |
| `STRATA_METAL_ARCHIVE` | flag | `—` | default | metal | — | Persistent MTLBinaryArchive disk pipeline cache on macOS (#8193, =0 disables) |
| `STRATA_METAL_ARCHIVE_DIR` | flag | `—` | opt-in | metal | — | Override directory for Metal binary archive pipeline cache (#8193) |
| `STRATA_METAL_ARENA_ELASTIC` | flag | `—` | opt-in | metal | — | Elastic dynamic free-memory expert arena on Metal (#10019) |
| `STRATA_METAL_ARENA_FROM_AVAIL` | int | `—` | rollback | metal | — | Metal expert arena on a Mac under 64 GB: 1 plans the arena from the free memory now (free + purgeable + clean file cache less the kept sh... |
| `STRATA_METAL_ARENA_GB` | float | `—` | opt-in | metal | MAC.md:71, MAC.md:319, README_MAC-Metal.md:67 | [auto] documented for users (docs/MAC.md:67), 1 more |
| `STRATA_METAL_CLASS_WASTE` | float | `0.15` | default | metal | — | [auto] tunable with a built-in default 0.15 (metal/src/engine/stream.cpp:129) |
| `STRATA_METAL_CONTIG` | int | `1` | opt-in | metal | MAC.md:318 | [auto] documented for users (docs/MAC.md:265) |
| `STRATA_METAL_DF2_CHAIN` | flag | `—` | rollback | metal | — | Default ON on Apple Silicon with KQP-Metal (0 disables): enables 2-block DFlash2 speculative chaining. |
| `STRATA_METAL_DF2_CHAIN_SURV` | float | `0.25` | opt-in | metal | — | Metal DFlash2 2-block chaining minimum survival-rate threshold (default 0.25). |
| `STRATA_METAL_DF2_OVERLAP` | int | `0` | rollback | metal | — | Default ON on Apple Silicon with KQP-Metal (0 disables): overlaps Metal DFlash2 drafting with verification. |
| `STRATA_METAL_EXP_CACHE_GB` | float | `—` | opt-in | metal | — | Override Metal LRU GPU expert cache budget (GB) when cold experts are enabled |
| `STRATA_METAL_F16` | flag | `—` | default | metal | MAC.md:324 | on by default for a resident IQ3_S or Q2_0 pack (found from the GGUF file name; metal window.cpp f16_auto_for; owner yes 2026-11-07; M5 M... |
| `STRATA_METAL_FQ8` | flag | `—` | rollback | metal | — | Default ON on Apple Silicon (0 disables): enables 100% bit-exact FQ8 decode kernel across T=1..64. |
| `STRATA_METAL_FUSE` | flag | `—` | default | metal | MAC.md:314 | [reviewed] "=0 turns off two decode fusions (same tokens, slower)"; fusion is on. [docs/MAC.md:261] |
| `STRATA_METAL_GDN_REUSE` | flag | `—` | opt-in | metal | MAC.md:315 | Added via consolidated community Qwen4 PR stack. |
| `STRATA_METAL_GYRO_TILES` | flag | `—` | opt-in | metal | MAC.md:166 | [auto] documented for users (docs/MAC.md:153) |
| `STRATA_METAL_IO_THREADS` | int | `6` | default | metal | — | [auto] tunable with a built-in default 6 (metal/src/engine/stream.cpp:151) |
| `STRATA_METAL_KEEPALIVE_MS` | float | `250.0` | default | metal | — | The GPU keep-alive's interval in milliseconds (default 250; 0 turns the keep-alive off). While idle, a tiny GPU job every interval keeps ... |
| `STRATA_METAL_KEEPALIVE_WINDOW_S` | float | `120.0` | default | metal | — | How long the GPU keep-alive runs after the last request, in seconds (default 120). After that the GPU memory is given back; it also pause... |
| `STRATA_METAL_KEEP_FREE_GB` | float | `—` | opt-in | metal | MAC.md:319 | [auto] documented for users (docs/MAC.md:266) |
| `STRATA_METAL_KEEP_HOST_WEIGHTS` | flag | `—` | opt-in | metal | MAC.md:323 | [auto] documented for users (docs/MAC.md:270) |
| `STRATA_METAL_KPROF` | int | `—` | opt-in | metal | MAC.md:325 | [auto] documented for users (docs/MAC.md:272) |
| `STRATA_METAL_KV_ELASTIC` | flag | `—` | opt-in | metal | — | Elastic K/V pools on Metal (#10019) |
| `STRATA_METAL_LAZY_FOLD` | flag | `—` | default | metal | MAC.md:314 | [reviewed] "=0 turns off" a decode fusion that is on by default. [docs/MAC.md:261] |
| `STRATA_METAL_LDB` | flag | `—` | rollback | metal | — | [reviewed] Batched loads kept (+2.0-2.9%, bit-exact) with STRATA_METAL_LDB=0 as the way back. [phaseA-tests/notes-mac-q.md:16] |
| `STRATA_METAL_LEAVE_SHARE` | float | `—` | opt-in | metal | MAC.md:320 | [auto] documented for users (docs/MAC.md:267) |
| `STRATA_METAL_MMA_DENSE` | flag | `—` | rollback | metal | — | Default ON on Apple Silicon (0 disables): enables Q8 fragment-order Metal MMA dense and hybrid-conv kernels. |
| `STRATA_METAL_MTP_CHAIN` | flag | `—` | opt-in | metal | MAC.md:312 | [auto] documented for users (docs/MAC.md:260) |
| `STRATA_METAL_MTP_OVERLAP` | flag | `—` | rollback | metal | — | [reviewed] MTP-layer K/V rows "now go to a second command queue"; switch turns the overlap off. [mac-q/RESULTS.md:104] |
| `STRATA_METAL_MTP_Q8` | flag | `—` | rollback | metal | MAC.md:311 | [auto] described as on by default (code); rollback wording at code; name first appears in v0.1.44 |
| `STRATA_METAL_PREFETCH` | int | `big ? 6 : 10` | default | metal | — | [auto] tunable with a built-in default big ? 6 : 10 (metal/src/engine/stream.cpp:159) |
| `STRATA_METAL_PREFETCH_MRU` | int | `big ? 0 : 1` | default | metal | — | [auto] tunable with a built-in default big ? 0 : 1 (metal/src/engine/stream.cpp:162) |
| `STRATA_METAL_PROMPT` | flag | `—` | opt-in | metal | MAC.md:273, MAC.md:307 | [auto] documented for users (docs/MAC.md:257) |
| `STRATA_METAL_PROMPT_CHUNK` | int | `—` | opt-in | metal | MAC.md:79, MAC.md:310 | [auto] documented for users (docs/MAC.md:75), 1 more |
| `STRATA_METAL_PROMPT_EXPERTS` | flag | `—` | opt-in | metal | MAC.md:316 | [auto] documented for users (docs/MAC.md:263) |
| `STRATA_METAL_PROMPT_GEMM_MIN` | int | `64` | default | metal | — | [auto] tunable with a built-in default 64 (metal/src/engine/window.cpp:2899) |
| `STRATA_METAL_PROMPT_M8_TAIL` | flag | `—` | default | metal | — | 8-row tail specialization in Metal resident expert GEMMs (#6434) |
| `STRATA_METAL_QSA_SCORE_T` | flag | `—` | rollback | metal | — | Added via consolidated community Qwen4 PR stack. |
| `STRATA_METAL_READ_SPLIT` | int | `1` | default | metal | — | [auto] tunable with a built-in default 1 (metal/src/engine/stream.cpp:152) |
| `STRATA_METAL_SEG_FILL` | string | `—` | opt-in | metal | — | added with the Hy4-Flash GGUF engine (f-hy4-e2e); not classified yet |
| `STRATA_METAL_STREAM` | flag | `—` | opt-in | metal | MAC.md:317 | [auto] documented for users (docs/MAC.md:264) |
| `STRATA_METAL_SUFFIX` | flag | `—` | rollback | metal | — | Default ON on Apple Silicon with KQP-Metal (0 disables): enables LOOK/SAM suffix drafter default on Metal. |
| `STRATA_METAL_TOPK_SPLIT` | flag | `—` | rollback | metal | — | Added via consolidated community Qwen4 PR stack. |
| `STRATA_METAL_TOPK_SPLIT_MIN` | int | `—` | opt-in | metal | — | Minimum context threshold for Metal split top-k (default 262144). |
| `STRATA_METAL_TRACE` | flag | `—` | opt-in | metal | MAC.md:325 | [auto] documented for users (docs/MAC.md:272) |
| `STRATA_METAL_VHEAD` | flag | `—` | rollback | metal | — | Default ON on Apple Silicon (0 disables): enables lossless Q8 bitplane vhead kernel. |
| `STRATA_METAL_WIRE_ARENA` | int | `—` | opt-in | metal | MAC.md:70, MAC.md:321 | [auto] documented for users (docs/MAC.md:66), 1 more |
| `STRATA_METAL_WRAP_PLE` | flag | `—` | rollback | metal | — | 1 = wrap the whole Gyro file including the PLE table, the behaviour before #6024 (8baf90170). Read by metal/src/engine/window.cpp. |
| `STRATA_MIRROR_DROP_CACHE` | flag | `—` | opt-in | sycl | INTEL.md:714 | Opt-in (=before), unset by default: drop GGUF page cache via posix_fadvise(POSIX_FADV_DONTNEED) before host-mirror allocation on Linux (e... |
| `STRATA_MIRROR_MIB` | int | `—` | opt-in | sycl | INTEL.md:195, INTEL.md:523, INTEL.md:536 | [auto] documented for users (docs/INTEL.md:134), 3 more |
| `STRATA_MLA_MMA` | flag | `—` | rollback | cuda-hip | — | =0: no matrix-unit path in the MLA kernel |
| `STRATA_MMQ_GROUP_SORT` | string | `—` | opt-in | cuda-hip | — | [auto] documented for users (docs/BATCHING.md:127) |
| `STRATA_MMQ_KQ` | flag | `—` | default | cuda-hip | COMMUNITY_BENCHMARKS.md:51, DETAILS.md:1259, QUANTS.md:37 | [auto] on by default for some GPU architectures only (NVIDIA cc>=8 src/core/nv_defaults.cpp:124=1); opt-in elsewhere; the variable overri... |
| `STRATA_MMVF_ROWS` | flag | `—` | default | cuda-hip, sycl | A770_SPEED_SPEC.md:144, A770_SPEED_SPEC.md:468, A770_SPEED_SPEC.md:509 | [auto] on by default for some GPU architectures only (gfx1151 src/core/arch_defaults.cpp:80=1); opt-in elsewhere; the variable overrides it |
| `STRATA_MMVQ_A2` | int | `—` | rollback | sycl | INTEL.md:539 | [auto] described as on by default (code); rollback wording at docs/INTEL.md:395; name first appears in v0.1.40.1 |
| `STRATA_MMVQ_IL` | flag | `—` | rollback | cuda-hip | MMVQ_IL_TABLE.md:1, MMVQ_IL_TABLE.md:5, OLDER_GPUS.md:253 | [auto] on unless set to 0 (src/core/verify.cpp:184); rollback wording at code; name first appears in v0.1.40.2 |
| `STRATA_MMVQ_IL_120` | flag | `—` | default | cuda-hip | DETAILS.md:1594, MMVQ_IL_TABLE.md:17 | [auto] on unless set to 0 (src/kernels/cuda/native_mmvq.cu:3881) |
| `STRATA_MMVQ_IL_121` | flag | `—` | default | cuda-hip | — | Default-on on GB10 sm_121: interleaved MMVQ decode path (PR #9620). |
| `STRATA_MMVQ_IL_86Q` | int | `—` | default | cuda-hip | — | Default-on on Ampere sm_86 via nv_defaults: cleanroom INT8 MMA/interleaved MMVQ decode. |
| `STRATA_MMVQ_IL_89` | string | `—` | opt-in | cuda-hip | DETAILS.md:1596, MMVQ_IL_TABLE.md:18, release-notes-0.2.7.md:23 | [auto] documented for users (docs/DETAILS.md:1315), 2 more |
| `STRATA_MMVQ_IL_PF` | int | `-1` | opt-in | cuda-hip | DETAILS.md:1937, MMVQ_IL_TABLE.md:40, MMVQ_IL_TABLE.md:42 | [reviewed] Documented opt-in =1 kernel, Q6_K only. [docs/DETAILS.md:1623] |
| `STRATA_MMVQ_IL_Q3K` | flag | `—` | default | cuda-hip | — | [auto] on unless set to 0 (src/kernels/cuda/native_mmvq.cu:3799) |
| `STRATA_MMVQ_IL_ROWS` | flag | `—` | opt-in | cuda-hip | MMVQ_IL_TABLE.md:32, MMVQ_IL_TABLE.md:33, MMVQ_IL_TABLE.md:34 | [auto] documented for users (docs/MMVQ_IL_TABLE.md:32), 2 more |
| `STRATA_MMVQ_IL_SM80` | flag | `—` | rollback | cuda-hip | DETAILS.md:1939, MMVQ_IL_TABLE.md:19, release-notes-0.2.7.md:23 | [reviewed] On by default for sm_80 in 0.2.7; =0 turns it off. [phaseA-tests/gh027/bodies/3712.md:1] |
| `STRATA_MMVQ_IL_T1` | flag | `—` | default | cuda-hip | — | [auto] on unless set to 0 (src/kernels/cuda/native_mmvq.cu:3798) |
| `STRATA_MMVQ_IL_WIDE` | flag | `—` | default | cuda-hip | DETAILS.md:1594, MMVQ_IL_TABLE.md:10 | Default on for existing measured architectures (sm_70/80/861/120/1201); set to 0 to disable. Ada (sm_89) remains opt-in via STRATA_MMVQ_I... |
| `STRATA_MMVQ_KREG` | flag | `—` | opt-in | sycl | INTEL.md:704 | Opt-in (=1), off by default: register-cached activation tiles in dense native_mmvq projections (engine/sycl/src/kernels/cuda/native_mmvq.... |
| `STRATA_MMVQ_WAVE_R` | int | `1` | opt-in | hip | — | Multi-row wave64 GEMV on gfx906 (#7274) |
| `STRATA_MMVQ_WIDE_32` | int | `—` | opt-in | sycl | INTEL.md:539 | [auto] documented for users (docs/INTEL.md:395) |
| `STRATA_MOE_SH9` | string | `0` | opt-in | cuda-hip | DETAILS.md:1630 | 9th-route Q8_0 shared expert folded into the q4_lite MoE fused gate/up and down PDL launches (0-ULP to shared_expert_multi; only for a 20... |
| `STRATA_MOE_W64_TC` | flag | `—` | rollback | cuda-hip | — | On desktop sm_120 (W64): Hot/Cold cnt>8 disjoint split + O(1) tile-split Swap-AB INT8 TC grouped MoE for K-quants (Q4_K/Q5_K/Q6_K) at wid... |
| `STRATA_MTP_2TIER_VOCAB` | flag | `—` | opt-in | cuda-hip | — | Opt-in 2-tier draft vocabulary auto-switching (0 MiB extra VRAM): requires a multi-script draft_vocab.bin subset in the MTP runtime folde... |
| `STRATA_MTP_BATCH_F16` | flag | `—` | rollback | cuda-hip, sycl | — | [reviewed] CUDA / HIP: on unless set to 0 (src/prefill/prefill.cpp:2319, the MTP drafter's prompt pass on FP16 GEMMs instead of Q8_0 MMQ;... |
| `STRATA_MTP_BATCH_RING` | flag | `—` | rollback | cuda-hip, sycl | — | [auto] on unless set to 0 (src/prefill/prefill.cpp:2268); rollback wording at rel1441perf/t1431src/docs/MULTI_GPU.md:109; name first appe... |
| `STRATA_MTP_COND_GRAPH` | flag | `—` | opt-in | cuda | — | Opt-in CUDA 12.4+ single-graph conditional MTP draft chain (cudaGraphCondTypeIf) with direct graph capture, fused step-end conditional ga... |
| `STRATA_MTP_CONF_TAU` | string | `—` | opt-in | cuda-hip | — | Opt-in cumulative MTP draft confidence threshold in (0, 1] (prod p_i >= tau) for adaptive K early-stop; keeps all computed drafts (T >= 2... |
| `STRATA_MTP_DUAL_STREAM` | flag | `—` | opt-in | cuda | — | Opt-in CUDA dual-stream MTP overlap on side_ (fc_emb \|\| fc_hid, K/V+append \|\| Q+norm_rope, and next-step hnorm+fc_hidden behind LM he... |
| `STRATA_MTP_FAST_PROB_SAMPLE` | flag | `—` | opt-in | cuda | — | Opt-in CUDA 2-kernel dynamic-top_k + inline-penalty + fused-select draft sampler for STRATA_SPEC_PROB=1 at temp > 0 (no-op under greedy t... |
| `STRATA_MTP_FUSE_HEAD_GR` | int | `—` | default | cuda-hip | — | MTP-only override for STRATA_FUSE_HEAD_GR; on by default under STRATA_Q4_OPT (0 disables without touching main Verifier) |
| `STRATA_MTP_FUSE_PICK` | int | `—` | default | cuda | — | on by default under STRATA_Q4_OPT on CUDA: fuses MTP argmax, top-1 prob, optional dvocab mapping, and R row select; =0 falls back to sepa... |
| `STRATA_MTP_HIP_PRIO` | flag | `—` | default | cuda-hip | — | [auto] described as on by default (release-v0.1.44.md:19) |
| `STRATA_MTP_KEEP` | flag | `—` | opt-in | cuda-hip | MULTI_GPU.md:226 | [auto] documented for users (docs/MULTI_GPU.md:226) |
| `STRATA_MTP_MULTI_COPY` | flag | `—` | default | cuda-hip | — | [auto] on unless set to 0 (src/kernels/verify_parity.cpp:132) |
| `STRATA_MTP_Q8_SM60` | flag | `—` | opt-in | cuda-hip | release-notes-0.2.7.md:53 | [reviewed] Off-by-default Pascal MTP GEMV subset option. [src/core/mtp.cpp:850] |
| `STRATA_MTP_ROOM_MIN` | flag | `—` | opt-in | cuda-hip | DETAILS.md:1333 | [reviewed] Listed as opt-in; RESULTS-NV2: A/B/C within noise. [gh-sweep-1031/INT-TRIAL2.md:95] |
| `STRATA_MTP_STOCH_TAU` | flag | `—` | opt-in | cuda-hip | — | Opt-in cumulative p_top1 early-stop threshold in (0, 1] for stochastic MTP drafting (STRATA_SPEC_PROB=1 with STRATA_SPEC_PROB_GATE=top, o... |
| `STRATA_NAN_GUARD` | int | `—` | rollback | cuda-hip | DETAILS.md:711 | [reviewed] NaN guard shipped in 0.1.43; =0 turns it off, "costs nothing measurable". [release-v0.1.43.md:36] |
| `STRATA_NATIVE_DENSE_ARENA` | string | `—` | opt-in | cuda-hip | — | Opt-in (off by default): =1 packs all NativeDense projection matrices and STRATA_HC_Q8 copies into one contiguous 256-byte-aligned cudaMa... |
| `STRATA_NC_CUDA_GRAPH` | int | `—` | opt-in | cuda-hip | — | NemoChonk engine (PR 10138 nc_engine.cu): 1 replays each GDP block in a CUDA graph; off by default; same as --cuda-graph 1. |
| `STRATA_NIB_GU_PROTO` | int | `0` | opt-in | cuda-hip | OLDER_GPUS.md:232 | [auto] documented for users (docs/OLDER_GPUS.md:242) |
| `STRATA_NO_ARENA_THP` | flag | `—` | opt-in | cuda-hip, sycl | QWEN4_35B.md:68, TROUBLESHOOTING.md:121, README.md:122 | unset: the engine decides (no huge-page request for the expert arena on an integrated gfx11 GPU under Linux: gfx1103, gfx1150, gfx1151; a... |
| `STRATA_NO_AVXVNNI` | int | `—` | opt-in | cpu | DETAILS.md:1326 | [auto] documented for users (docs/DETAILS.md:1088) |
| `STRATA_NO_DOT_X4` | flag | `—` | rollback | cpu | — | disable 4-row shared-activation AVX-512 VNNI dot_*_x4 kernels and fall back to single-row dots |
| `STRATA_NO_IQ128` | flag | `—` | default | cpu, cuda-hip | — | [auto] on unless set to 0 (src/kernels/cpu/native_expert.cpp:479) |
| `STRATA_NO_IQ256` | flag | `—` | default | cpu, cuda-hip, sycl | README.md:122 | [reviewed] Turns off the IQ256 gather path that is used by default. [code comment (IQ3_S AVX-2 gather)] |
| `STRATA_NO_IQ4NL` | flag | `—` | default | cpu | — | [auto] on unless set to 0 (src/kernels/cpu/native_expert.cpp:640) |
| `STRATA_NO_IQ4XS512` | flag | `—` | default | cpu | — | [auto] on unless set to 0 (src/kernels/cpu/native_expert.cpp:518) |
| `STRATA_NO_IQ512` | flag | `—` | rollback | cpu | — | [reviewed] Kill-switch for the AVX-512 IQ multi-token kernels that are on by default. [src/kernels/cpu/native_expert.cpp] |
| `STRATA_NO_IQ512X1` | flag | `—` | default | cpu | — | [auto] on unless set to 0 (src/kernels/cpu/native_expert.cpp:500) |
| `STRATA_NO_KQ512` | flag | `—` | rollback | cpu | DETAILS.md:1253 | =1 never takes the AVX-512 VNNI rows of UD-Q4_K_XL's Q4_K gate/up and Q5_1 / Q8_0 down experts (kq_avx512.cpp, bit-exact against the one-... |
| `STRATA_NO_MMVQ_ROWS2` | flag | `—` | default | cuda-hip, sycl | DETAILS.md:1580, NVIDIA_V100.md:57 | [checked] per-card rule picks one or two rows; =1 forces one row everywhere, =0 two everywhere (src/kernels/cuda/native_mmvq.cu:1346); tu... |
| `STRATA_NO_NVFP4_256` | flag | `—` | default | cpu | NVFP4.md:138 | [auto] on unless set to 0 (src/kernels/cpu/native_expert.cpp:615) |
| `STRATA_NO_NVFP4_512` | flag | `—` | default | cpu | NVFP4.md:133 | [auto] on unless set to 0 (src/kernels/cpu/native_expert.cpp:608) |
| `STRATA_NO_Q50_512` | flag | `—` | default | cpu | — | [auto] on unless set to 0 (src/kernels/cpu/native_expert.cpp:657) |
| `STRATA_NO_Q8K_AVX1` | flag | `—` | default | cpu | — | [auto] on unless set to 0 (src/kernels/cpu/native_expert.cpp:322) |
| `STRATA_NO_Q8K_AVX2` | flag | `—` | default | cpu | — | [auto] on unless set to 0 (src/kernels/cpu/native_expert.cpp:316) |
| `STRATA_NO_TQ_KERNELS` | int | `—` | opt-in | cpu | GYRO.md:264 | [auto] documented for users (docs/GYRO.md:274) |
| `STRATA_NUMA_ARENA` | flag | `—` | opt-in | cpu, cuda-hip | NVIDIA_V100.md:71 | PR #6554/#6529: NUMA node-pinned first-touch host expert arena placement |
| `STRATA_NUMA_BALANCING` | flag | `—` | default | cuda-hip | — | Linux HIP only: the engine sets MPOL_LOCAL at the top of main() when kernel.numa_balancing is on and no memory policy was set; =keep leav... |
| `STRATA_NUMA_CARD` | string | `—` | rollback | cuda-hip | — | [reviewed] On by default on Linux hosts with more than one memory node: the engine keeps its threads on the graphics card's node, so the ... |
| `STRATA_NUMA_POOL` | flag | `—` | rollback | cpu, cuda-hip | DETAILS.md:1492, release-notes-0.2.2.md:11 | [reviewed] NUMA split turned on by default in 0.2.2; =0 turns it off. [phaseA-tests/_issues_dump/3667.md:51] |
| `STRATA_NUMA_SPLIT` | string | `—` | rollback | cpu, cuda-hip | DETAILS.md:1492, release-notes-0.2.2.md:11 | [reviewed] 0.2.2 auto-splits the CPU pool per NUMA node; variables turn it off. [docs/release-notes-0.2.2.md:11] |
| `STRATA_NV8211` | string | `—` | opt-in | cuda-hip | DETAILS.md:1622, DETAILS.md:1626, DETAILS.md:1628 | 1 = every NVIDIA card takes the speed parts of the community NVIDIA work (PR #8211, 0.1.76): the kernel and drafting / batching parts beh... |
| `STRATA_NVFP4_DEC_SM120` | flag | `—` | opt-in | cuda | — | opt-in SM120 Blackwell NVFP4 decode kernel override in engine/src/kernels/cuda/nvfp4_decode_sm120.cu:388 |
| `STRATA_NVFP4_DOWN_SUB8` | flag | `—` | rollback | cuda-hip | — | Set to 0 to disable 8-lane mode-8 NVFP4 down rows with n_ff=512 in engine/src/kernels/cuda/iq_kernels.cu. |
| `STRATA_NVFP4_GU_SUB16` | flag | `—` | rollback | cuda-hip | — | Set to 0 to disable 16-lane mode-8 NVFP4 gate/up rows at 2048/512 in engine/src/kernels/cuda/iq_kernels.cu. |
| `STRATA_NVFP4_PREFETCH` | int | `2048` | default | cpu | — | [auto] tunable with a built-in default 2048 (src/kernels/cpu/nvfp4_avx2.cpp:51) |
| `STRATA_NV_CHUNK` | flag | `—` | rollback | cuda | DETAILS.md:1612, DETAILS.md:1613 | [reviewed] Auto chunk 32768 on cc>=8.0 became default; STRATA_NV_CHUNK=0/16/1 are escapes (v0.2.11). [round0212/PLAN.md:124] |
| `STRATA_NV_Q4` | flag | `—` | opt-in | cuda-hip | DETAILS.md:1637, QWEN4_35B.md:365 | strata-q4-lite: the NVIDIA speed path (alias of STRATA_BW_Q4=1). Needs a build with -DQ4LITE_BW_Q4=ON (CMake default OFF; the CUDA 13 pac... |
| `STRATA_NV_Q4_EXACT` | flag | `—` | opt-in | cuda-hip | — | Lossless/bit-exact greedy mode for strata-q4-lite when STRATA_NV_Q4=1 or STRATA_BW_Q4=1 is active (alias of STRATA_BW_Q4_EXACT=1; default... |
| `STRATA_OWNED_PRICE` | flag | `—` | opt-in | cuda-hip, sycl | DETAILS.md:1329, INTEL.md:720 | [auto] documented for users (docs/DETAILS.md:1090) |
| `STRATA_PARK_ASYNC` | flag | `—` | opt-in | cuda, cuda-hip | DETAILS.md:1912, DETAILS.md:1920, DETAILS.md:1921 | [reviewed] Documented conversation-cache park option for slow host links; off unless set. [docs/DETAILS.md:1598] |
| `STRATA_PARK_COPY_THREADS` | int | `8` | opt-in | cuda-hip | — | PR #6546: host thread count for parallel conversation park/restore memcpy |
| `STRATA_PARK_HOST_MEMCPY` | flag | `—` | opt-in | cuda-hip | — | PR #6546: parallel host memcpy for conversation park/restore |
| `STRATA_PARK_SEGPOOL_MIB` | int | `0` | default | cuda-hip | — | on by default on Linux (lane PARK-POOL): unset = an arena of min(2 GiB, a quarter of the conversation cache) in 64 MiB steps (none under ... |
| `STRATA_PARK_TRACE` | flag | `—` | opt-in | cuda-hip | DETAILS.md:1924 | [auto] documented for users (docs/DETAILS.md:1610) |
| `STRATA_PARK_VRAM_MIB` | int | `0` | opt-in | cuda-hip | DETAILS.md:1923 | [auto] documented for users (docs/DETAILS.md:1609) |
| `STRATA_PARTIAL_PIN` | int | `—` | opt-in | cuda-hip, sycl | UNSLOTH_Q4.md:233 | [reviewed] Opt-in pinning, "nothing changes when unset". [pr-priorities/RESULTS-NV.md:143] |
| `STRATA_PARTIAL_PIN_GIB` | float | `24.0` | opt-in | cuda-hip, sycl | UNSLOTH_Q4.md:233 | [auto] documented for users (docs/UNSLOTH_Q4.md:204) |
| `STRATA_PASCAL_DP4A` | flag | `—` | default | cuda-hip | — | Default-on on Pascal sm_60/sm_61 via nv_defaults: cleanroom 4x DP4A decode path. |
| `STRATA_PATTN_SM60` | int | `0` | opt-in | cuda-hip | OLDER_GPUS.md:176, release-notes-0.2.7.md:53 | [auto] documented for users (docs/OLDER_GPUS.md:175), 1 more |
| `STRATA_PA_FAST` | flag | `—` | default | hip, sycl | AMD_HIP.md:518, RADEON_780M.md:92, RADEON_780M.md:110 | [auto] on by default for some GPU architectures only (? src/core/arch_defaults.cpp:165=1; gfx1151 (Windows) src/core/arch_defaults.cpp:17... |
| `STRATA_PA_I8_TR` | int | `0` | default | cuda-hip | — | Default-on on sm_80+ via nv_defaults: transposed mma.m16n8k32 INT8 QSA prompt attention (PR #9540). |
| `STRATA_PA_I8_UNION` | int | `0` | opt-in | cuda-hip | — | Opt-in (=1) unified INT8 prompt-attention kernel variant on CUDA. |
| `STRATA_PA_TRIM` | int | `—` | default | hip | — | [reviewed] Defaults in the code: trim 2 + rpf on; PA_TRIM=0\|1\|2 selects variants. [notes-strix-pf.md:30] |
| `STRATA_PA_V2T` | flag | `—` | opt-in | cuda-hip | DETAILS.md:1420 | [auto] documented for users (docs/DETAILS.md:1158) |
| `STRATA_PCIE_AUTO_CANON` | flag | `—` | opt-in | cuda-hip | — | [reviewed] "Windows: opt-in (=1); RTX 5070 decoded 3% slower with it". [src core (code comment)] |
| `STRATA_PCIE_COLD_PREFILL` | int | `-1` | default | cuda-hip | — | NemoChonk engine: 1 (the default) streams cold host-RAM experts over PCIe during a prefill of 32 tokens or more on sm_80+; 0 turns it off. |
| `STRATA_PCIE_FAST_LINK` | string | `—` | opt-in | cuda-hip | — | [#8859] Opt-in: on a discrete GPU with a fast PCIe link (>= 20 GB/s measured, link >= 0.75 x the resident rate) the spill share rule goes... |
| `STRATA_PCIE_FRAC_DEFAULT` | flag | `—` | opt-in | cuda-hip, hip, sycl | AMD_HIP.md:489, AMD_HIP.md:597, AMD_HIP.md:607 | [auto] offered as a user switch (strata_control/speed_switches.py:47) |
| `STRATA_PCIE_K_RULE` | string | `—` | opt-in | cuda-hip | DETAILS.md:1254 | [reviewed] Flag with "defaults unchanged"; +102% on 2-worker pool, off unless set. [round0211/RESULTS-HYBRID.md:41] |
| `STRATA_PCIE_MIN1` | int | `—` | opt-in | cuda-hip | README.md:9, README.md:30 | [reviewed] Stays opt-in (RubenTorney opt-ins). [review-144.md:354] |
| `STRATA_PCIE_SIDE` | flag | `—` | opt-in | cuda-hip | — | Verify side stream for PCIe transfers (#10461) |
| `STRATA_PEER_AUTONOMOUS` | int | `0` | opt-in | cuda-hip | SECOND_GPU.md:114, SECOND_GPU.md:119 | Opt-in (PR #7310): a whole decode window with no host in it, the second card polls the doorbell. Exact only when every expert is on one o... |
| `STRATA_PEER_AUTONOMOUS_FORCE` | flag | `—` | opt-in | cuda-hip | SECOND_GPU.md:116, SECOND_GPU.md:119 | Opt-in, for testers: runs the autonomous window on a main card that is not sm_120 (it did not start on 2x RTX 4090). See docs/SECOND_GPU.md. |
| `STRATA_PEER_AUTONOMOUS_LOSSY` | flag | `—` | opt-in | cuda-hip | SECOND_GPU.md:115 | Opt-in, changes answers: keeps STRATA_PEER_AUTONOMOUS on when experts are on neither card; their share is left out of the window. See doc... |
| `STRATA_PEER_DIRECT_SIGNAL` | int | `—` | opt-in | cuda-hip | SECOND_GPU.md:113 | Opt-in (PR #7310, reviewed 2026-12-01): with --peer-device, the peer card raises a layer's flag itself through a mapped host word when th... |
| `STRATA_PEER_HEAD_SPLIT` | string | `—` | opt-in | cuda | NVIDIA_V100.md:70, NVIDIA_V100.md:93 | PR #6529: split LM head across NVLink peer GPU on sm_70 |
| `STRATA_PEER_HOT` | float | `0.45` | default | cuda-hip, sycl | — | [auto] tunable with a built-in default 0.45 (src/program/generate.cpp:5879) |
| `STRATA_PEER_HOT_AT` | int | `8700` | default | cuda-hip, sycl | — | [auto] tunable with a built-in default 8700 (src/program/generate.cpp:5881) |
| `STRATA_PEER_NO_P2P` | int | `—` | opt-in | cuda, cuda-hip | SECOND_GPU.md:85 | [reviewed] Workaround for opt-in peer mode first-request fault (26/26 clean); hardware workaround. [rel212/BODY-FULL.md:259] |
| `STRATA_PENALTY_PROMPT` | flag | `—` | opt-in | cuda-hip, metal, sycl | DETAILS.md:658 | [auto] documented for users (docs/DETAILS.md:566) |
| `STRATA_PF_BATCH` | int | `0` | opt-in | cuda-hip | DETAILS.md:1943, DETAILS.md:1948 | [auto] documented for users (docs/DETAILS.md:1629), 1 more |
| `STRATA_PF_BATCH_COPY` | int | `0` | opt-in | sycl | INTEL.md:711 | Opt-in (=1), off by default: coalesce adjacent prefill ring expert uploads into batched host-to-device DMA copies (engine/sycl/src/prefil... |
| `STRATA_PF_BK64` | flag | `—` | default | cuda-hip | — | [auto] on unless set to 0 (src/prefill/wmma_gemm.cu:696) |
| `STRATA_PF_DENSE_FP4` | int | `0` | opt-in | cuda-hip | — | code_default=0 in engine/src/prefill/dense_fp4_tc.cu:392; opt-in Blackwell FP4 dense prefill tensor-core path |
| `STRATA_PF_DM16` | flag | `—` | default | cuda-hip | RADEON_780M.md:117 | [auto] on by default for some GPU architectures only (gfx1151 (Windows) src/core/arch_defaults.cpp:189=1); opt-in elsewhere; the variable... |
| `STRATA_PF_DMA_PAGEABLE` | flag | `—` | opt-in | sycl | INTEL.md:344 | [auto] documented for users (docs/INTEL.md:264) |
| `STRATA_PF_DQ_FUSED` | flag | `—` | default | sycl | — | [auto] on unless set to 0 (sycl/src/prefill/prefill.cpp:4576) |
| `STRATA_PF_F16` | flag | `—` | default | cuda-hip, hip | STRIX_HALO.md:158, STRIX_HALO.md:242, STRIX_HALO.md:243 | [auto] on by default for some GPU architectures only (gfx1151 (Windows) src/core/arch_defaults.cpp:185=1); opt-in elsewhere; the variable... |
| `STRATA_PF_FUSED` | flag | `—` | default | cuda, cuda-hip, hip | AMD_HIP.md:330, AMD_HIP.md:587, AMD_HIP.md:961 | [auto] on by default for some GPU architectures only (gfx1151 (Windows) src/core/arch_defaults.cpp:196=1; gfx1103 / gfx1150 / gfx1151 (Li... |
| `STRATA_PF_FUSED_F16` | flag | `—` | opt-in | cuda-hip | DETAILS.md:1943, DETAILS.md:1949 | [checked] sm_80+ opt-in, changes output at rounding level (src/prefill/moe_fused_iq.cu:1731); documented for users in docs/DETAILS.md:162... |
| `STRATA_PF_FUSED_IQ2S` | string | `—` | opt-in | cuda-hip | DETAILS.md:1250 | [reviewed] "OPT-IN (STRATA_PF_FUSED_IQ2S=1)" fused IQ2_S/IQ4_XS gate/up on gfx12. [notes-amd-q.md:19] |
| `STRATA_PF_FUSED_IQ2X` | string | `—` | rollback | hip | — | [OWN-4A 11-10] IQ2_XXS / IQ2_XS gate/up (the IQ3_XXS pack, the IQ2_XS sets) on the fused prompt kernels: default ON on gfx12 under Linux ... |
| `STRATA_PF_FUSED_KQ` | string | `—` | rollback | cuda, cuda-hip | DGX_SPARK_LINUX.md:113, QUANTS.md:37, STRIX_HALO.md:157 | [11-12] CUDA: the K-quant experts of UD-Q4_K_XL (Q4_K / Q5_K gate/up with a Q5_1 or Q8_0 down) are read by Strata's fused prompt kernels ... |
| `STRATA_PF_FUSED_KQD` | flag | `—` | rollback | cuda-hip | — | In a q4_lite CUDA build (Qwen4-35B-A3B on the `strata` GGUF engine) the prompt experts of UD-Q4_K_XL (a Q4_K / Q5_K gate/up with a Q5_K /... |
| `STRATA_PF_FUSED_NATIVE` | flag | `—` | opt-in | cuda-hip | AMD_HIP.md:330, DETAILS.md:1446 | [auto] documented for users (docs/AMD_HIP.md:303), 1 more |
| `STRATA_PF_FUSED_NT` | int | `—` | opt-in | cuda-hip | DETAILS.md:1943, DETAILS.md:1947 | [auto] documented for users (docs/DETAILS.md:1629), 1 more |
| `STRATA_PF_FUSED_Q2N` | flag | `—` | opt-in | cuda-hip | DETAILS.md:1421, DETAILS.md:1441, DETAILS.md:1445 | [auto] documented for users (docs/DETAILS.md:1159), 3 more |
| `STRATA_PF_FUSED_Q50` | flag | `—` | rollback | cuda-hip, hip | — | [OWN-4A 11-10] Q5_0 down layers (UD-IQ4_XS-v31) on the fused prompt kernels: default ON on gfx12 under Linux (0.2.15, owner 11-10) and on... |
| `STRATA_PF_FUSED_SM75` | flag | `—` | opt-in | cuda-hip | DETAILS.md:1420 | [auto] documented for users (docs/DETAILS.md:1158) |
| `STRATA_PF_FUSED_SM75_IQ` | flag | `—` | rollback | cuda-hip | — | [reviewed] On a Turing card (sm_75) the i-quant gate/up pairs run on the fused kernels when STRATA_PF_FUSED_SM75 is on; 0 here puts them ... |
| `STRATA_PF_FUSED_SM75_KQ` | flag | `—` | rollback | cuda-hip | — | On a Turing card (sm_75) the K-quant and Q8_0 prompt-expert pairs (Q4_K / Q5_K gate/up with a Q5_1 or Q8_0 down, Q6_K or Q8_0 gate/up wit... |
| `STRATA_PF_FUSED_WS` | flag | `—` | opt-in | cuda-hip | DETAILS.md:1943, DETAILS.md:1950 | [auto] documented for users (docs/DETAILS.md:1629), 1 more |
| `STRATA_PF_FUSE_COMBINE_WRITE` | flag | `—` | default | cuda-hip | — | Desktop sm_120 default (=0 opt-out): 1-block-per-token bit-exact fused FP32 moe_combine + gr_write_norm_rs (zero bo DRAM round-trip, 100%... |
| `STRATA_PF_FUSE_INJECT` | flag | `—` | opt-in | cuda | — | Opt-in CUDA (=1 fuse, =2 live parity check vs bf16_proj) fusing next-half HC inject dot product into gr_write_norm_rs_tok_kernel. |
| `STRATA_PF_GEMM` | flag | `—` | default | cuda-hip, hip, sycl | AMD_HIP.md:335, AMD_HIP.md:517, AMD_HIP.md:989 | [auto] on by default for some GPU architectures only (? src/core/arch_defaults.cpp:164=1; gfx1151 (Windows) src/core/arch_defaults.cpp:17... |
| `STRATA_PF_GEMM_W8A8` | int | `0` | default | cuda-hip | — | Default-on on sm_80+ via nv_defaults: W8A8 INT8 Tensor Core prefill GEMMs (PR #9927). |
| `STRATA_PF_GROUP_SCRATCH` | flag | `—` | opt-in | cuda-hip | DETAILS.md:1331 | [reviewed] Listed among opt-ins checked as off unless set. [gh-sweep-1031/INT-TRIAL2.md:95] |
| `STRATA_PF_HC_REGION` | int | `—` | opt-in | cuda, cuda-hip | DETAILS.md:1331, DETAILS.md:1631 | Places the HC read scratch (xn16/lo/lo16/gated) in the shared attention/MoE prompt region (~63 KiB/tok less, claimed bit-exact): 1 on, 0 ... |
| `STRATA_PF_I8` | flag | `—` | opt-in | sycl | INTEL_INT8_EXPERTS.md:15 | [reviewed] Int8 prompt path on B70, +20% at 1K prompt, identical output. [phaseA-tests/notes-151-b70.md:15] |
| `STRATA_PF_KQ_GROUP` | string | `—` | rollback | sycl | INTEL.md:527 | [reviewed] The kquants' (GSQ-RCO-Q3_K_XXS / Q3_K / Q3_K_XL / Q4_K_S) Q2_K / Q3_K / Q2_0 expert layers on the grouped XMX GEMM on Battlema... |
| `STRATA_PF_MXFP8` | int | `0` | opt-in | cuda, cuda-hip | — | code_default=0 in engine/src/prefill/gemm_mxfp8.cuh:500; opt-in Blackwell cuBLASLt MXFP8 dense prefill GEMM |
| `STRATA_PF_MXFP8_CACHE_MIB` | int | `—` | opt-in | cuda-hip | — | MXFP8 weight cache slab size in MiB (active with STRATA_PF_MXFP8=1) in engine/src/prefill/gemm_mxfp8.cuh:289 |
| `STRATA_PF_MXFP8_HCDOWN` | flag | `—` | opt-in | cuda, cuda-hip | — | Enable MXFP8 hc_down GEMM on sm_120 (requires STRATA_PF_MXFP8=1): fuses xn_fp8 quant into R16 HC write at T>=4096 when STRATA_PF_R16=1 an... |
| `STRATA_PF_MXFP8_IQD` | int | `—` | opt-in | cuda-hip | — | code_default=0 in engine/src/prefill/moe_fp8_mxf_tc.cu:1646; opt-in (=1) Blackwell sm_120a/sm_121a MXFP8 v3 MoE prefill coverage for i-qu... |
| `STRATA_PF_MXFP8_MIN_T` | int | `—` | opt-in | cuda-hip | — | minimum prompt tokens for MXFP8 dense prefill (active with STRATA_PF_MXFP8=1) in engine/src/prefill/gemm_mxfp8.cuh:441 |
| `STRATA_PF_MXFP8_MOE` | int | `0` | opt-in | cuda-hip | — | code_default=0 in engine/src/prefill/moe_fp8_mxf_tc.cu:724; opt-in Blackwell MXFP8 MoE prefill tensor-core path |
| `STRATA_PF_MXFP8_MOE_V2` | flag | `—` | opt-in | cuda-hip | — | Fallback toggle (=1) to select the v2 WR=128xTR=128 MXFP8 MoE kernel instead of the v3 WR=256xTR=128 super-tile when STRATA_PF_MXFP8_MOE=1. |
| `STRATA_PF_MXFP8_N512` | flag | `—` | opt-in | cuda-hip | — | Opt-in (=1, active with STRATA_PF_MXFP8=1) lowers MXFP8 dense prefill min_n from 1024 to 512 for direct Q8_0 and Q6_K projections (attn_k... |
| `STRATA_PF_OWN_CHUNK` | int | `0` | opt-in | cuda-hip | — | code_default=0 in engine/src/program/generate.cpp:10353; opt-in (=1 auto up to prefill_auto_max, or =N cap) raises owned prefill chunk ab... |
| `STRATA_PF_P1A` | flag | `—` | default | cuda-hip, hip | — | on by default for some GPU architectures only (gfx1151 (Windows) src/core/arch_defaults.cpp:212=1); opt-in elsewhere; the variable overri... |
| `STRATA_PF_P1A_FL3` | flag | `—` | opt-in | cuda-hip | — | opt-in Phase-1a FL3 prefill MoE path in engine/src/prefill/moe_p1a.cu:517 |
| `STRATA_PF_P1A_L2` | flag | `—` | opt-in | cuda-hip, hip | — | with STRATA_PF_P1A on gfx1151: also the Q5_K gate/up and Q8_0 down layers on the P1A kernels; not measured as a default |
| `STRATA_PF_P1A_PLAIN` | flag | `—` | rollback | cuda-hip | — | default off in engine/src/prefill/moe_p1a.cu:516; =1 rolls back Phase-1a prefill MoE to plain kernel |
| `STRATA_PF_PAD` | string | `—` | default | cuda-hip, hip, sycl | AMD_HIP.md:335, AMD_HIP.md:1002, GDN_CONTRACT.md:42 | [auto] on by default for some GPU architectures only (gfx1151 src/core/arch_defaults.cpp:75=1); opt-in elsewhere; the variable overrides it |
| `STRATA_PF_PEER_CPU` | int | `—` | opt-in | cuda-hip | — | [reviewed] Release note: stays off; owner approved as opt-in. [rel212/BODY-FULL.md:175] |
| `STRATA_PF_PEER_STREAM` | string | `0.35` | default | cuda-hip, sycl | NVIDIA_V100.md:87 | [auto] tunable with a built-in default 0.35 (src/prefill/prefill.cpp:2646) |
| `STRATA_PF_PLAIN_FLOOR` | string | `—` | rollback | cuda-hip | — | In a build without llama.cpp's MMQ that loads the plain Q2_0 pack (not a native pack) on a discrete CUDA card, prompt chunks of 1,536 tok... |
| `STRATA_PF_R16` | flag | `—` | opt-in | cuda | — | Zero-VRAM scaled FP16 hyper-connection residual (R16 = fp16(R * 0.25)) during CUDA prefill, halving residual DRAM traffic. |
| `STRATA_PF_S120_MID_ALL` | flag | `—` | rollback | cuda-hip | — | RTX 5090 / RTX PRO 6000 (170 / 188 SMs) take the 128-row fused tile from 112 routed rows an expert, as the 100-149 SM cards do, for the w... |
| `STRATA_PF_SG_DOT` | flag | `—` | opt-in | cuda | — | Opt-in CUDA vectorized BF16 dot-product kernel for shared-expert scalar gate m.sg (replacing N=1 cublasGemmEx). |
| `STRATA_PF_SHARE_OWN` | string | `—` | rollback | cuda-hip | AMD_HIP.md:666 | A prompt layer on which the CPU prefill share took experts keeps the staged fused entry and the int8 kernels for the GPU's own experts, i... |
| `STRATA_PF_SLOT_EVENTS` | flag | `—` | opt-in | cuda-hip | — | Release fused prefill ring slots with one event per batch (#6813) |
| `STRATA_PF_SMALL` | flag | `—` | default | cuda-hip | — | [auto] described as on by default (code) |
| `STRATA_PF_SMALL_FUSED` | flag | `—` | rollback | cuda-hip | — | Way back for the small-card prompt path (CUDA, one card, native pack, default chunk under 8,192 tokens): unset, the native fused expert k... |
| `STRATA_PF_STAGED_FO` | flag | `—` | rollback | cuda-hip | STRIX_HALO.md:156 | [reviewed] The staged walk's fused group entry for a layer that has no MMQ tile but that the fused kernels cover (UD-Q4_K_XL on gfx1151 w... |
| `STRATA_PF_SWITCH_MIN_T` | int | `—` | opt-in | cuda-hip, hip, sycl | AMD_HIP.md:990, STRIX_HALO.md:128, STRIX_HALO.md:138 | [reviewed] STRIX_HALO.md section 5 sets it for users to keep default numerics on short prompts. [_issues_dump/2021.md:6] |
| `STRATA_PF_TQ_G11` | string | `—` | default | hip | — | on by default on the RX 7000 cards (gfx1100 / gfx1101 / gfx1102) in a build without llama.cpp's MMQ: the fused prompt kernels take Gyro-S... |
| `STRATA_PF_TQ_G1151` | string | `—` | default | hip | — | on by default on Windows gfx1151 in a build without llama.cpp's MMQ (the fused prompt kernels take Gyro-S's trellis experts; include/stra... |
| `STRATA_PF_W16_CACHE_MIB` | flag | `—` | rollback | cuda-hip | — | [reviewed] Default on for batch slots on Linux CUDA (62853e78d, 0.2.9); =0 turns it off. [round0212/RESULTS-QUICK.md:76] |
| `STRATA_PF_W8A8_CACHE` | flag | `—` | rollback | cuda-hip | — | Rollback switch (=0) for persistent row-scaled W8A8 dense prefill weight cache on CUDA (default on when VRAM headroom >= 3 GiB). |
| `STRATA_PF_W8A8_CACHE_MIB` | int | `—` | opt-in | cuda-hip | — | Override VRAM budget in MiB for the persistent W8A8 dense prefill weight cache (default 3072 MiB). |
| `STRATA_PF_WMMA` | flag | `—` | opt-in | cuda | NVIDIA_V100.md:39, NVIDIA_V100.md:73, NVIDIA_V100.md:87 | [auto] documented for users (docs/NVIDIA_V100.md:39), 2 more |
| `STRATA_PF_WMMA2` | flag | `—` | opt-in | cuda-hip | NVIDIA_V100.md:74, NVIDIA_V100.md:134 | [auto] documented for users (docs/NVIDIA_V100.md:62), 1 more |
| `STRATA_PF_XMX` | string | `—` | rollback | sycl | INTEL.md:339, INTEL.md:526, INTEL.md:527 | [reviewed] XMX on A-series became default (xmxdef); =0 gives the old logits. [phaseA-tests/notes-148-intel.md:89] |
| `STRATA_PF_XMX_ROWS` | int | `200` | default | sycl | — | [auto] tunable with a built-in default 200 (sycl/src/prefill/prefill.cpp:4464) |
| `STRATA_PIN_BY_NEED` | flag | `—` | opt-in | cuda-hip | DETAILS.md:296, DETAILS.md:1396, DETAILS.md:1407 | [auto] offered as a user switch (strata_control/tune_knobs.py:118) |
| `STRATA_PIN_GUARD` | int | `—` | opt-in | cuda-hip | TROUBLESHOOTING.md:294 | [auto] documented for users (docs/TROUBLESHOOTING.md:279) |
| `STRATA_PIN_RESERVE_GIB` | float | `—` | opt-in | cuda-hip | TROUBLESHOOTING.md:294 | [auto] documented for users (docs/TROUBLESHOOTING.md:279) |
| `STRATA_PIN_RESERVE_MIB` | int | `—` | default | cuda-hip | DETAILS.md:298 | [reviewed] Tuning knob for pinned-arena reserve; no on/off story. [gh-sweep-1028/WORKLIST-ENGINE.md:311] |
| `STRATA_PIN_XFER` | flag | `—` | opt-in | hip | — | HIP/AMD staged pageable weight copies toggle (#9341) |
| `STRATA_PIPED_CONCURRENT` | int | `—` | opt-in | cuda-hip | AMD_HIP.md:314, BATCHING.md:293, BATCHING.md:328 | [auto] documented for users (docs/AMD_HIP.md:287), 2 more |
| `STRATA_PIPED_CONCURRENT_PRIO` | int | `—` | opt-in | cuda-hip | BATCHING.md:295 | [auto] documented for users (docs/BATCHING.md:233) |
| `STRATA_PIPED_DECODE_MAX_MS` | float | `0.0` | opt-in | cuda-hip | BATCHING.md:393 | [auto] documented for users (docs/BATCHING.md:331) |
| `STRATA_PIPED_DECODE_MIN_MS` | float | `0.0` | opt-in | cuda-hip | BATCHING.md:394 | [auto] documented for users (docs/BATCHING.md:332) |
| `STRATA_PIPED_LAUNCH_FIRST` | flag | `—` | opt-in | cuda-hip | — | Opt-in launch-first scheduling for one-row-per-slot self-committing pipelined batch windows; default off and unavailable with piped MTP. |
| `STRATA_PIPED_MTP` | string | `—` | opt-in | cuda, cuda-hip | BATCHING.md:538, BATCHING.md:541, BATCHING.md:561 | [reviewed] Shipped as opt-in in 0.2.7 with --batch-mtp. [phaseA-tests/gh027/bodies/3794.md:1] |
| `STRATA_PIPED_READ_PIECE` | int | `—` | opt-in | cuda-hip | BATCHING.md:390, BATCHING.md:797 | [auto] documented for users (docs/BATCHING.md:328), 1 more |
| `STRATA_PIPELINE_ADAPT_ASYNC` | int | `—` | rollback | cuda-hip | — | [auto] described as on by default (code); rollback wording at code; name first appears in v0.1.40.2 |
| `STRATA_PIPELINE_AUTO` | string | `—` | opt-in | cuda-hip, sycl | MULTI_GPU.md:189 | [auto] documented for users (docs/MULTI_GPU.md:183) |
| `STRATA_PIPELINE_AUTO_MIN_STAGES` | int | `3` | default | cuda-hip | — | [auto] tunable with a built-in default 3 (src/program/generate.cpp:5681) |
| `STRATA_PIPELINE_DEBUG` | flag | `—` | opt-in | cuda-hip, sycl | MULTI_GPU.md:203 | [auto] documented for users (docs/MULTI_GPU.md:197) |
| `STRATA_PIPE_ADAPT_EVERY` | string | `—` | opt-in | cuda-hip | BATCHING.md:465, BATCHING.md:474, BATCHING.md:700 | [reviewed] "(opt-in; unset or 0: off, as before)". [code comment (generate.cpp)] |
| `STRATA_PIPE_BYIELD_NODRAIN` | flag | `—` | opt-in | cuda-hip | BATCHING.md:146 | [reviewed] Documented =1 batching behaviour switch, off by default. [docs/BATCHING.md:121] |
| `STRATA_PLE_AUTO_MMAP` | int | `—` | rollback | cuda-hip, sycl | DETAILS.md:1265 | [reviewed] =1 keeps the old auto-mmap switch; 0.1.43.1 keeps direct by default. [phaseA-tests/notes-1431-r2.md:6] |
| `STRATA_PLE_AUTO_RAM` | string | `—` | default | cuda-hip | AMD_HIP.md:339, AMD_HIP.md:474, README.md:49 | [reviewed] Automatic conversation-cache RAM sizing; variable tunes/turns off. [amd-regress/AMD-RDNA2-RDNA3-REGRESSION.md:27] |
| `STRATA_PLE_BATCH` | flag | `—` | default | cuda-hip, sycl | OLDER_GPUS.md:104, RADEON_780M.md:87, STRIX_HALO.md:117 | [auto] on by default for some GPU architectures only (gfx1151 src/core/arch_defaults.cpp:87=1); opt-in elsewhere; the variable overrides it |
| `STRATA_PLE_BONUS_EARLY` | int | `—` | opt-in | cuda-hip | — | Added via consolidated community Qwen4 PR stack. |
| `STRATA_PLE_COMPACT` | flag | `—` | opt-in | cuda-hip | DETAILS.md:1952, README.md:135 | [auto] documented for users (docs/DETAILS.md:1638) |
| `STRATA_PLE_COPY_STREAM` | flag | `—` | opt-in | cuda-hip | DETAILS.md:1952, README.md:135 | [reviewed] PR 3779 option, off by default, falls back safely. [phaseA-tests/gh027/gates/3779-sm80-checklist.md:12] |
| `STRATA_POOL_CCD_LOCAL` | flag | `—` | opt-in | cpu | — | Added via consolidated community Qwen4 PR stack. |
| `STRATA_POOL_CORES` | flag | `—` | opt-in | cuda-hip, sycl | DETAILS.md:1518, release-notes-0.2.2.md:17 | [reviewed] Experimental, off by default --pool-cores option, documented. [notes-022-cores.md:33] |
| `STRATA_POOL_DEP` | flag | `—` | default | cpu | DETAILS.md:1320, DETAILS.md:1752 | the CPU pool's per-expert dependency queue (a layer's down rows start when its gate/up rows are done); bit-exact, window -2.9% on an RTX ... |
| `STRATA_POOL_STATIC` | flag | `—` | opt-in | cuda-hip | DETAILS.md:1320 | PR #6550: static worker row slices in CPU expert pool for L3 cache reuse |
| `STRATA_PP890_LOG` | string | `—` | opt-in | cuda-hip | — | =1 prints the PP890 proof lines (the expert pair and per-layer lines) on the first prompt; also on with STRATA_PREFILL_TIMING; quiet by d... |
| `STRATA_PP890_MOE` | flag | `—` | default | cuda-hip | RADEON_780M.md:116, RADEON_780M.md:117, RADEON_780M.md:119 | on by default on Windows gfx1150 (the Radeon 890M) through the arch-default table (src/core/arch_defaults.cpp); the fused IQ-quant prompt... |
| `STRATA_PREFILL_ALWAYS_BORROW` | flag | `—` | opt-in | cuda-hip | — | default off in engine/src/program/generate.cpp:23915; opt-in prefill scratch borrowing override |
| `STRATA_PREFILL_AUTO_MAX` | int | `8192` | opt-in | cuda-hip, sycl | DETAILS.md:1258, DETAILS.md:1613 | [reviewed] Documented chunk cap; nothing sets it by default on Strix. [phaseA-tests/round0212/RESULTS-STRIX.md:168] |
| `STRATA_PREFILL_BORROW` | flag | `—` | opt-in | cuda, cuda-hip, hip | STRIX_HALO.md:150, STRIX_HALO_WINDOWS.md:81 | [auto] documented for users (docs/STRIX_HALO.md:221), 1 more |
| `STRATA_PREFILL_CPU_SHARE` | flag | `0.0` | default | cuda-hip, hip, sycl | AMD_HIP.md:314, COMMUNITY_BENCHMARKS.md:52, DETAILS.md:407 | [reviewed] CPU prefill share is armed by default in places (gfx12, below 1,024 tokens); variable tunes or disables. [phaseA-tests/amd-q/R... |
| `STRATA_PREFILL_CPU_SHARE_AUTO` | string | `—` | rollback | cuda-hip | DETAILS.md:1250, DETAILS.md:1252 | =0 keeps the default CPU prompt share's limit 3,072 tokens and 8-token experts; unset: the limit and expert width follow the card's PCIe ... |
| `STRATA_PREFILL_CPU_SHARE_BATCH` | flag | `—` | opt-in | cuda-hip | DETAILS.md:1250 | [reviewed] "inconclusive / no gain on GB10; keep as an opt-in". [pr-priorities/RESULTS-NV.md:133] |
| `STRATA_PREFILL_CPU_SHARE_MAX` | int | `—` | opt-in | cuda-hip | DETAILS.md:1250, DETAILS.md:1251, DETAILS.md:1252 | [reviewed] Documented CPU share extension, off by default. [release-v0.1.41.md:66] |
| `STRATA_PREFILL_CPU_SHARE_NT` | flag | `0` | opt-in | cuda-hip | DETAILS.md:1251, DETAILS.md:1252 | experts of up to N tokens may go to the CPU prompt share (default: 8; on a compute capability 12.0 card the link rule STRATA_PREFILL_CPU_... |
| `STRATA_PREFILL_DENSE_DP4A` | flag | `—` | default | cuda-hip | — | Auto-enabled on non-TC Turing (GTX 16xx), opt-in on sm_61+: __dp4a dense prefill GEMM (PR #9974). |
| `STRATA_PREFILL_DENSE_I8_TC` | int | `0` | opt-in | cuda-hip | — | code_default=0 in engine/src/kernels/cuda/dense_i8_tc.cu:1256; opt-in INT8 tensor-core dense prefill GEMM |
| `STRATA_PREFILL_EQUAL` | string | `—` | opt-in | cuda-hip, sycl | DETAILS.md:1328, INTEL.md:70, README.md:90 | [auto] documented for users (docs/DETAILS.md:1089) |
| `STRATA_PREFILL_FIRST` | int | `0` | opt-in | sycl | INTEL.md:271, INTEL.md:535 | [auto] documented for users (docs/INTEL.md:197), 1 more |
| `STRATA_PREFILL_GROUP_GATHER` | int | `—` | default | cuda-hip, sycl | DETAILS.md:1358 | [reviewed] Grouped gather is default; =0 turns it off with no gain measured. [docs/DETAILS.md:1117] |
| `STRATA_PREFILL_HELP` | int | `—` | opt-in | cuda-hip, sycl | BATCHING.md:313, GYRO.md:367, MULTI_GPU.md:148 | [reviewed] Documented multi-GPU option, "slower from 1.5K, so it stays off". [docs/MULTI_GPU.md:288] |
| `STRATA_PREFILL_HELP_FRAC` | float | `-1.0` | opt-in | cuda-hip, sycl | MULTI_GPU.md:148 | [auto] documented for users (docs/MULTI_GPU.md:148) |
| `STRATA_PREFILL_HOST_PLAN` | flag | `—` | opt-in | cuda-hip | DETAILS.md:360, DETAILS.md:1255, release-notes-0.2.0.md:61 | [auto] documented for users (docs/DETAILS.md:308), 2 more |
| `STRATA_PREFILL_ISSUER` | int | `—` | opt-in | cuda-hip, sycl | DETAILS.md:1383 | [auto] documented for users (docs/DETAILS.md:1144) |
| `STRATA_PREFILL_LAYER_MAJOR` | flag | `—` | opt-in | cuda, cuda-hip | release-notes-0.2.7.md:20 | [reviewed] PREFILL_LAYER_MAJOR=1 opt-in with gains on small cards. [checklist-143.md:28] |
| `STRATA_PREFILL_LEND_PCT` | int | `85` | default | cuda-hip, sycl | — | [auto] tunable with a built-in default 85 (src/program/generate.cpp:6132) |
| `STRATA_PREFILL_LM_EVEN` | flag | `—` | default | cuda-hip | — | [auto] on unless set to 0 (src/prefill/prefill.cpp:6550) |
| `STRATA_PREFILL_LM_MARGIN_MIB` | int | `96` | default | cuda-hip | — | [auto] tunable with a built-in default 96 (src/prefill/prefill.cpp:6571) |
| `STRATA_PREFILL_LM_TOKENS` | int | `—` | default | cuda-hip | — | [auto] described as on by default (code) |
| `STRATA_PREFILL_LOAN_WALK` | flag | `—` | rollback | cuda-hip | — | [reviewed] "STRATA_PREFILL_LOAN_WALK=0 keeps the rounded chunk"; a prompt piece below the walk floor lends buffers for the staged walk (d... |
| `STRATA_PREFILL_MMQ` | int | `—` | opt-in | cuda-hip, sycl | AMD_HIP_PERFORMANCE.md:15, AMD_HIP_PERFORMANCE.md:19, INTEL.md:308 | [auto] documented for users (docs/AMD_HIP.md:394), 15 more |
| `STRATA_PREFILL_NVFP4` | flag | `—` | default | cuda-hip, hip | DGX_SPARK_LINUX.md:114, NVFP4.md:87, NVFP4.md:285 | [auto] on by default for some GPU architectures only (sm_121 src/core/nv_defaults.cpp:67=w4a4); opt-in elsewhere; the variable overrides it |
| `STRATA_PREFILL_PIPE` | float | `0.0` | opt-in | cuda-hip | MULTI_GPU.md:151 | [auto] documented for users (docs/MULTI_GPU.md:152) |
| `STRATA_PREFILL_RAM_RESERVE_MIB` | flag | `—` | opt-in | cuda-hip | — | override the #2090 host RAM reserve in MiB when sizing gfx11/gfx12 auto prompt chunks (#6687) |
| `STRATA_PREFILL_RING` | flag | `—` | default | cuda, cuda-hip, sycl | AMD_HIP_PERFORMANCE.md:21, DETAILS.md:361, DETAILS.md:1260 | [reviewed] Ring size tuning; default ring in place, variable sets size (=96 way back). [phaseA-tests/round0211/RESULTS-R9700ONE.md:4] |
| `STRATA_PREFILL_ROUTED_STREAM` | flag | `—` | opt-in | cuda-hip | DETAILS.md:1375 | [reviewed] Documented "(opt-in; ...)"; round0211 saw 0.0% on one card but doc lists it. [docs/DETAILS.md:1136] |
| `STRATA_PREFILL_ROUTED_STREAM_DEPTH` | int | `16` | opt-in | cuda-hip | DETAILS.md:1376 | [auto] documented for users (docs/DETAILS.md:1137) |
| `STRATA_PREFILL_STAGED_SPARSE_EV` | int | `—` | opt-in | cuda-hip | DETAILS.md:1389, DETAILS.md:1406 | Sparse copied events in staged prefill walk (#7712) |
| `STRATA_PREFILL_STAGE_GRP` | int | `—` | opt-in | cuda-hip | DETAILS.md:1400 | Staged prefill ring group size (#7713) |
| `STRATA_PREFILL_STREAM_AHEAD` | int | `—` | default | cuda-hip | — | [reviewed] Stream-ahead is on; =0 gave no change in a regression check. [notes-1431-regress.md:29] |
| `STRATA_PREFILL_STREAM_ALL` | flag | `—` | opt-in | sycl | INTEL.md:534 | [auto] documented for users (docs/INTEL.md:390) |
| `STRATA_PREFILL_STREAM_MIN` | int | `—` | rollback | cuda-hip, sycl | AMD_HIP.md:314, STRIX_HALO.md:139, STRIX_HALO.md:144 | [reviewed] The chunk size from which a prompt chunk takes the long-prompt path (1,024 by default). On Windows gfx1151 with a layer set th... |
| `STRATA_PREFILL_TAIL_LOAN` | flag | `—` | rollback | cuda-hip | — | [reviewed] "STRATA_PREFILL_TAIL_LOAN=0 keeps the stream floor's tail"; the lent fused MoE buffers are sized for the segment's own short l... |
| `STRATA_PREFILL_WARM` | flag | `—` | default | cuda-hip, hip | AMD_HIP.md:337, release-notes-0.2.1.md:48, README.md:39 | [reviewed] Warm-up tunable; mixed-arch HIP skips it by default since 0.2.1. [docs/release-notes-0.2.1.md:48] |
| `STRATA_PREFILL_YIELD_TOKENS` | string | `—` | opt-in | cuda-hip | — | [int-oneeng-fix] architecture-branch switch (0.2.30 arch): off by default (prefill yield every N tokens for waiting writers; also --prefi... |
| `STRATA_PREFILL_YIELD_TOKENS_EXACT` | string | `—` | opt-in | cuda-hip | — | [int-oneeng-fix] architecture-branch switch (0.2.30 arch): off by default (exact form of STRATA_PREFILL_YIELD_TOKENS) |
| `STRATA_PREFIX_AUTO_CKPT` | flag | `—` | opt-in | cuda-hip | — | Opt-in consolidated PR #9141 switch (STRATA_PREFIX_AUTO_CKPT) |
| `STRATA_PREFIX_COW` | flag | `—` | opt-in | cuda-hip, sycl | — | Opt-in consolidated PR #9141 switch (STRATA_PREFIX_COW) |
| `STRATA_PRIMARY_DEVICE` | int | `0` | opt-in | cuda, cuda-hip | SECOND_GPU.md:126, SECOND_GPU.md:130 | [auto] documented for users (docs/SECOND_GPU.md:110), 1 more |
| `STRATA_PROFILE_PRIOR_ENTRIES` | float | `—` | default | sycl | — | [reviewed] Default prior set to 800k; variable tunes it. [phaseA-tests/notes-144-intel.md:38] |
| `STRATA_PROMPT_ATTN_ESIMD` | int | `1` | rollback | sycl | INTEL.md:17 | [reviewed] "on by default for Battlemage ... Set =0 to turn it off" (0.2.9). [rel029/BODY-FINAL.md:28] |
| `STRATA_PROMPT_ATTN_IMMA` | flag | `—` | opt-in | cuda-hip | DETAILS.md:1355, DETAILS.md:1832 | [reviewed] Perf, opt-in int8 tensor-core prompt attention. [sweep-141.md:86] |
| `STRATA_PROMPT_ATTN_OLD` | flag | `—` | rollback | cuda-hip, sycl | NVIDIA_V100.md:43, NVIDIA_V100.md:116, OLDER_GPUS.md:142 | [reviewed] Bit-identical new prompt attention path shipped in 0.1.22; =1 restores old behaviour. [release-v0.1.22.md:6] |
| `STRATA_PROMPT_ATTN_P2` | int | `-1` | opt-in | cuda-hip | — | CUDA sm_80+ G<=8 QSA prompt attention fast paths (0=default 0-ULP Free-Half i8v3, 1=2-pass Q.K + Free-Half s16 P.V, 2=2-pass Q.K + Free-H... |
| `STRATA_PROMPT_ATTN_UNION` | int | `—` | opt-in | sycl | INTEL.md:702 | Opt-in (=1), off by default: 8-query selection-union XMX prompt attention on Battlemage (engine/sycl/src/kernels/cuda/qsa_prompt_attn_uni... |
| `STRATA_PROMPT_DIRECT` | flag | `—` | opt-in | cuda-hip | QUANTS.md:134 | [reviewed] Stays opt-in (Linux). [review-144.md:348] |
| `STRATA_PROMPT_TOPK_SPLIT` | flag | `—` | rollback | metal | — | Added via consolidated community Qwen4 PR stack. |
| `STRATA_PROMPT_V6` | int | `4` | default | metal | — | [auto] tunable with a built-in default 4 (metal/src/engine/prompt_chain.inc:83) |
| `STRATA_PROMPT_V7` | flag | `—` | rollback | metal | — | Metal prompt tile override (`0` to roll back, or a tile pair). |
| `STRATA_PW_WITH_BATCH` | flag | `—` | opt-in | cuda-hip, sycl | DETAILS.md:1332, INTEL.md:735 | [reviewed] Documented opt-in; advance but not default-on (RESULTS-NV2). [docs/DETAILS.md:1093] |
| `STRATA_Q2_BITPLANE` | flag | `—` | opt-in | cpu | DETAILS.md:1325, README.md:66 | [reviewed] Listed as opt-in speed switch (#706). [release-v0.1.40.md:64] |
| `STRATA_Q2_WARP` | flag | `—` | rollback | cuda-hip | DETAILS.md:1418 | [auto] described as on by default (code); rollback wording at code; name first appears in v0.1.45 |
| `STRATA_Q36_CHUNK` | int | `—` | rollback | cuda-hip | QWEN36.md:110 | [reviewed] STRATA_Q36_CHUNK=512 gives the old size after bigger default chunk (0.1.45). [docs/QWEN36.md:110] |
| `STRATA_Q36_CKPT_EVERY` | flag | `—` | opt-in | cuda-hip | — | PR #6508: token interval between GDN state checkpoints in strata-q36 |
| `STRATA_Q36_CKPT_N` | flag | `—` | opt-in | cuda-hip | — | PR #6508: max GDN state checkpoints kept in strata-q36 serve mode |
| `STRATA_Q36_FIXED_SLOTS` | flag | `—` | opt-in | cuda-hip | QWEN36.md:91 | [auto] documented for users (docs/QWEN36.md:91) |
| `STRATA_Q36_KEEP_PACKED` | flag | `—` | default | cuda-hip | — | [auto] on unless set to 0 (src/qwen35/q36_engine.cu:2830) |
| `STRATA_Q36_KEEP_STAGING` | flag | `—` | rollback | cuda-hip | — | =1: the old q36 hybrid-fit plan with the staging pair, no fallback without it (RESULTS-0217-FIXENG.md) |
| `STRATA_Q36_MTP_SAMPLED` | flag | `—` | opt-in | cuda-hip | — | PR #6536: allow MTP drafting on sampled (non-greedy) strata-q36 requests |
| `STRATA_Q36_NO_MMQ` | flag | `—` | default | cuda-hip | — | [auto] on unless set to 0 (src/qwen35/q36_engine.cu:1374) |
| `STRATA_Q36_NO_MTP_CPU` | flag | `—` | default | cuda-hip | — | [auto] on unless set to 0 (src/qwen35/q36_engine.cu:2827) |
| `STRATA_Q36_OLD_KERNELS` | flag | `—` | default | cuda-hip | QWEN36.md:118 | [auto] on unless set to 0 (src/qwen35/q36_engine.cu:1577) |
| `STRATA_Q36_PEER_FIXED` | flag | `—` | opt-in | cuda-hip | — | PR #6425: keep strata-q36 peer-device expert placement fixed without dynamic swaps |
| `STRATA_Q36_PEER_SWAPS` | int | `4` | opt-in | cuda-hip | — | PR #6425: dynamic expert swaps on strata-q36 peer device |
| `STRATA_Q36_PEER_SWAP_MIB` | int | `512` | opt-in | cuda-hip | — | PR #6425: VRAM budget in MiB for strata-q36 peer-device expert swaps |
| `STRATA_Q36_PEER_SWAP_QUIET` | flag | `—` | opt-in | cuda-hip | — | PR #6425: suppress per-swap diagnostic logs in strata-q36 peer mode |
| `STRATA_Q36_READ_WINDOWS` | int | `—` | opt-in | cuda-hip | QWEN36.md:67, QWEN36.md:225 | [reviewed] Documented tunable of read-time windows for Qwen3.6. [phaseA-tests/split145/v1/docs/QWEN36.md:61] |
| `STRATA_Q36_VERIFY` | flag | `—` | opt-in | cuda-hip | QWEN36.md:117 | [auto] documented for users (docs/QWEN36.md:117) |
| `STRATA_Q45_PACKED` | flag | `—` | default | cuda-hip | — | Default-on on GB10 sm_121 via nv_defaults: packed Q4_0/Q5_0 MMVQ decode (PR #9620). |
| `STRATA_Q4S_DEC_SG16` | flag | `—` | rollback | sycl | — | Rollback switch (=0) for Battlemage SG16 grouped Q4S expert decode kernel (default on). |
| `STRATA_Q4S_DP4A` | flag | `—` | default | cuda-hip | — | Default-on on sm_61+: zero-I2F dp4a Q4S expert decode/verify kernel. |
| `STRATA_Q4S_EXACT` | flag | `—` | opt-in | cuda-hip, hip, sycl | — | [int-oneeng-fix] Q4S experts on the main engine: =1 keeps the exact (0-ULP) grouped kernels instead of the fast forms (CUDA, HIP, SYCL) |
| `STRATA_Q4S_I8_WMMA` | flag | `—` | default | hip | — | 1-pass Wave32 INT8 WMMA Q4S prefill on gfx11/gfx12 (=0 disables) |
| `STRATA_Q4S_I8_XMX` | flag | `—` | rollback | sycl | — | Rollback switch (=0) for Battlemage INT8 XMX Q4S expert prefill panel GEMM (default on). |
| `STRATA_Q4S_PCIE_TIER` | flag | `—` | rollback | cuda-hip | — | [oneeng] =0 turns off the page-locked host tier of the Q4S experts that did not get a VRAM slot on the main route (NVIDIA; the misses the... |
| `STRATA_Q4S_PCIE_TIER_KEEP_MIB` | int | `—` | opt-in | cuda-hip | — | [oneeng] RAM in MiB the page-locked tier leaves free (default max(3 GiB, RAM/10)); for tests that emulate a smaller PC. |
| `STRATA_Q4S_PCIE_TIER_MIB` | int | `—` | opt-in | cuda-hip | — | [oneeng] upper bound in MiB on the page-locked tier (default: no bound beyond the RAM rule). |
| `STRATA_Q4S_R97_SDOT4` | flag | `—` | opt-in | hip | — | RDNA4 Q4S TB=8 LDS sudot4 decode/verify kernel override (default off unless enabled on gfx1201). |
| `STRATA_Q4S_RDNA2_SDOT4` | flag | `—` | default | hip | — | RDNA2 (gfx103x) INT8 sdot4 Q4S prefill (=0 falls back to fdot2) |
| `STRATA_Q4S_SWAP_FILE` | flag | `—` | rollback | cuda-hip | — | [oneeng] =1 lets the adaptive swaps bring in experts the page-locked tier does not hold (read from the mapped file); off by default when ... |
| `STRATA_Q4S_TIER_LENT` | flag | `—` | rollback | cuda-hip | — | [oneeng] =0 pins only the experts without a VRAM slot; by default the tier also holds the coldest slotted experts the prompt path borrows... |
| `STRATA_Q4S_TIER_PCIE` | flag | `—` | rollback | cuda-hip | — | [oneeng] =1 reads every miss the page-locked tier holds over PCIe (the share before oneeng-0232); by default the automatic PCIe share (Pc... |
| `STRATA_Q4S_WMMA` | flag | `—` | rollback | hip | — | AMD-ONE 0.2.33: the HIP gfx11 / gfx12 WMMA prompt-expert tile of the Q4S route (q4s_expert_hip_wmma.inc), on by default; =0 is the scalar... |
| `STRATA_Q4S_XMX` | flag | `1` | rollback | sycl | — | [int-oneeng-fix] SYCL Q4S prefill on the XMX matrix engines, on by default; =0 runs the exact grouped kernel. B70 sycl_q4s_parity 12-09: ... |
| `STRATA_Q4_ARCH` | flag | `—` | opt-in | cuda-hip, metal | — | [int-oneeng-fix] master switch of the architecture branch: =1 turns on the q4_arch_flag / q4_arch_int / sub_on switches (strata/core/q4_a... |
| `STRATA_Q4_ARCH_EXACT` | flag | `—` | opt-in | cuda-hip, sycl | — | [int-oneeng-fix] the architecture switches in their exact form only (lossy ones stay off); unset = 0.2.29 behaviour |
| `STRATA_Q4_ASYNC_ELASTIC` | string | `—` | opt-in | cuda-hip | — | [int-oneeng-fix] architecture-branch switch (0.2.30 arch): off by default; STRATA_Q4_ARCH=1 turns it on (exact form unless lossy) |
| `STRATA_Q4_ATTN_EAGER` | flag | `—` | rollback | cuda-hip | — | strata-q4-lite: set runs the decode attention layers eagerly (outside the CUDA graph, host position) instead of inside the captured segme... |
| `STRATA_Q4_BF16_GATES` | flag | `—` | opt-in | cuda-hip, hip | — | [int-oneeng-fix] architecture-branch switch (0.2.30 arch): off by default; STRATA_Q4_ARCH=1 turns it on (exact form unless lossy) |
| `STRATA_Q4_CONST_LUT` | int | `0 (STRATA_Q4_ARCH=1: the arch value)` | opt-in | cuda-hip | — | [int-oneeng-fix] architecture-branch switch (0.2.30 arch): off by default; STRATA_Q4_ARCH=1 turns it on (exact form unless lossy). 1 = pr... |
| `STRATA_Q4_DF2_VOCAB` | int | `—` | opt-in | sycl | — | Explicit path to the 64K draft_vocab.bin frequency screen for SYCL strata-q4-lite DFlash2 when no --mtp-draft-vocab or sibling file is pr... |
| `STRATA_Q4_DYN_DRAFT_K` | flag | `—` | opt-in | cuda-hip | — | [int-oneeng-fix] architecture-branch switch (0.2.30 arch): off by default; STRATA_Q4_ARCH=1 turns it on (exact form unless lossy) (SpecMo... |
| `STRATA_Q4_D_ARGMAX` | flag | `—` | rollback | cuda-hip | — | strata-q4-lite decode: multi-block argmax with a ticket merge (default on; 0 = Ling's single-block kernel). Same tie rule, greedy ids ide... |
| `STRATA_Q4_D_DP4A` | int | `0 (STRATA_Q4_ARCH=1: the arch value)` | opt-in | cuda-hip | — | [int-oneeng-fix] architecture-branch switch (0.2.30 arch): off by default; STRATA_Q4_ARCH=1 turns it on (exact form unless lossy) |
| `STRATA_Q4_D_HC` | flag | `—` | rollback | cuda-hip | — | strata-q4-lite decode, one token: the hyper-connection read in two launches (norm + rotation + down + inject, then up + mix) with explici... |
| `STRATA_Q4_D_MI` | flag | `—` | rollback | cuda-hip | — | strata-q4-lite decode graph, one token: moe_merge and hc_inject in one launch (default on; 0 = off). |
| `STRATA_Q4_D_PDL` | flag | `—` | opt-in | cuda-hip | — | strata-q4-lite, sm_90+: programmatic dependent launch for the hc up/mix kernel and Ling's single-token GEMVs (default off). |
| `STRATA_Q4_D_PLE` | flag | `—` | rollback | cuda-hip | — | strata-q4-lite decode graph, one token: the PLE rows are issued at the top of forward and collected just before the PLE layer so the GPU ... |
| `STRATA_Q4_D_ROUTER` | flag | `—` | rollback | cuda-hip | — | strata-q4-lite decode: the router and the GDN a/b dot rows issue all float4 loads before the first use (same arithmetic, default on; 0 = ... |
| `STRATA_Q4_D_S8F` | flag | `—` | rollback | cuda-hip | — | strata-q4-lite decode: GEMV straight over the file form of S8_K (262-byte superblocks), bit-identical to the packed kernel, used for the ... |
| `STRATA_Q4_D_WIN` | flag | `—` | rollback | cuda-hip | — | strata-q4-lite: windows of 5..16 rows (verify windows) run on the packed / file-form GEMV with NT = N (default on inside a window; 0 = Li... |
| `STRATA_Q4_ELASTIC_IX` | flag | `—` | opt-in | cuda-hip | — | [int-oneeng-fix] architecture-branch switch (0.2.30 arch): off by default (the old notes call it STRATA_QSA_ELASTIC_IX) |
| `STRATA_Q4_ELASTIC_KEEP` | flag | `—` | rollback | hip | — | strata-q4-lite on HIP: ON by default. The KV chunks grown past the start size stay mapped after a request instead of going back to the ex... |
| `STRATA_Q4_FORCE_CTX` | string | `—` | opt-in | sycl | — | Keep the requested --max-ctx in SYCL strata-q4-lite without automatic VRAM headroom clamping on smaller Intel Arc cards. |
| `STRATA_Q4_GDN_FUSE_IN` | flag | `—` | opt-in | cuda-hip | — | [int-oneeng-fix] architecture-branch switch (0.2.30 arch): off by default; STRATA_Q4_ARCH=1 turns it on (exact form unless lossy) |
| `STRATA_Q4_GDN_FUSE_IN_EXACT` | flag | `—` | opt-in | cuda-hip | — | [int-oneeng-fix] architecture-branch switch (0.2.30 arch): off by default (exact form of STRATA_Q4_GDN_FUSE_IN) |
| `STRATA_Q4_GDN_TC_NORM` | string | `—` | opt-in | cuda-hip | — | [int-oneeng-fix] architecture-branch switch (0.2.30 arch): off by default; STRATA_Q4_ARCH=1 turns it on (exact form unless lossy) |
| `STRATA_Q4_GDN_TC_TILES` | int | `0` | opt-in | cuda-hip | — | strata-q4-lite CUDA: value tiles a head of the tensor-core GDN scan (1, 2 or 4); default 2 when the card has at least 2 x value-heads SMs... |
| `STRATA_Q4_GRAPH` | flag | `—` | rollback | cuda-hip, hip | — | strata-q4-lite: 0 turns the CUDA-graph decode segments off (on by default); for finding a graph-capture problem. |
| `STRATA_Q4_HC_BF16` | flag | `—` | opt-in | cuda-hip | — | [int-oneeng-fix] architecture-branch switch (0.2.30 arch): off by default; STRATA_Q4_ARCH=1 turns it on (exact form unless lossy) (lossy:... |
| `STRATA_Q4_HC_BF16_EXACT` | flag | `—` | opt-in | cuda-hip | — | [int-oneeng-fix] architecture-branch switch (0.2.30 arch): off by default (exact form of STRATA_Q4_HC_BF16) |
| `STRATA_Q4_HC_DPB` | int | `2 (STRATA_Q4_ARCH=1: the arch value)` | opt-in | cuda-hip, hip | — | [int-oneeng-fix] architecture-branch switch (0.2.30 arch): off by default; STRATA_Q4_ARCH=1 turns it on (exact form unless lossy) (value ... |
| `STRATA_Q4_HIP_NO_CHUNK` | flag | `—` | rollback | hip | — | strata-q4-lite on HIP: set sends every prompt token through the window kernels instead of the FP32 chunk scan of prefill/gdn_chunk.cu (A/... |
| `STRATA_Q4_LAZY_MODULES` | string | `—` | opt-in | cuda-hip | — | strata-q4-lite CUDA: set to keep CUDA's lazy kernel-module loading; by default main() sets CUDA_MODULE_LOADING=EAGER (unless the user set... |
| `STRATA_Q4_MOE_1PASS` | int | `—` | rollback | sycl | — | Intel Arc (SYCL), Battlemage: the grouped routed-expert XMX kernels run the 1-pass path when the prompt batch has at least 256 expert row... |
| `STRATA_Q4_MOE_TC` | int | `1` | default | cuda-hip, hip | — | strata-q4-lite (CUDA sm_70+): routed experts of prefill batches on the tensor-core grouped kernels (default 1; 0 = the scalar grouped ker... |
| `STRATA_Q4_MOE_TC_MIN_N` | flag | `64` | default | cuda-hip | — | strata-q4-lite: smallest batch (tokens) for the tensor-core grouped experts (default 64); smaller batches use the scalar grouped / per-pa... |
| `STRATA_Q4_MOE_TC_MODE` | int | `0` | default | cuda-hip | — | strata-q4-lite: activation split of the tensor-core grouped experts: 0 = fp16 hi + lo (default), 1 = three terms, 4 = fp16 activations only. |
| `STRATA_Q4_MOE_UNIFIED` | flag | `—` | opt-in | cuda-hip | — | [int-oneeng-fix] architecture-branch switch (0.2.30 arch): off by default; STRATA_Q4_ARCH=1 turns it on (exact form unless lossy) (unifie... |
| `STRATA_Q4_MOE_UNIFIED_EXACT` | flag | `—` | opt-in | cuda-hip | — | [int-oneeng-fix] architecture-branch switch (0.2.30 arch): off by default (exact form of STRATA_Q4_MOE_UNIFIED) |
| `STRATA_Q4_MONOMOE` | flag | `—` | opt-in | cuda-hip | — | [int-oneeng-fix] architecture-branch switch (0.2.30 arch): off by default; explicit opt-in only (STRATA_Q4_ARCH=1 does not turn it on) |
| `STRATA_Q4_MONOMOE_EXACT` | flag | `—` | opt-in | cuda-hip | — | [int-oneeng-fix] architecture-branch switch (0.2.30 arch): off by default (exact form of STRATA_Q4_MONOMOE) |
| `STRATA_Q4_MORE_PREFETCH` | string | `—` | opt-in | cuda-hip | — | [int-oneeng-fix] architecture-branch switch (0.2.30 arch): off by default; STRATA_Q4_ARCH=1 turns it on (exact form unless lossy) (MoRE e... |
| `STRATA_Q4_MTP_BF16` | flag | `—` | opt-in | cuda-hip | — | [int-oneeng-fix] architecture-branch switch (0.2.30 arch): off by default; STRATA_Q4_ARCH=1 turns it on (exact form unless lossy) |
| `STRATA_Q4_MTP_F32` | flag | `—` | opt-in | cuda-hip | — | [int-oneeng-fix] architecture-branch switch (0.2.30 arch): off by default (=1 keeps the MTP head in FP32 when the architecture switches a... |
| `STRATA_Q4_M_NORM_FUSE` | flag | `—` | opt-in | cuda-hip | — | [int-oneeng-fix] architecture-branch switch (0.2.30 arch): off by default; STRATA_Q4_ARCH=1 turns it on (exact form unless lossy) (the ol... |
| `STRATA_Q4_NOFUSE` | flag | `—` | rollback | cuda-hip | — | strata-q4-lite: set turns the fused hyper-connection read (q4_hc.cu) off and runs the separate kernels (A/B and bug hunting). |
| `STRATA_Q4_NO_CHUNK` | flag | `—` | rollback | cuda-hip | — | strata-q4-lite on CUDA: set sends every prompt token through the window kernels instead of the FP32 chunk scan of prefill/gdn_chunk.cu (A... |
| `STRATA_Q4_NO_PACK` | flag | `—` | rollback | cuda-hip, sycl | — | strata-q4-lite: set does not build the packed S8_K single-token GEMV weights (the earlier unpacked kernels run; uses less memory, decodes... |
| `STRATA_Q4_NO_SCREEN` | flag | `—` | opt-in | cuda-hip | — | [int-oneeng-fix] architecture-branch switch (0.2.30 arch): off by default (=1 never loads the MTP screen head) |
| `STRATA_Q4_ONE_STREAM` | flag | `—` | rollback | cuda-hip, hip | — | strata-q4-lite: set runs the shared expert on the main stream instead of the second stream (A/B and bug hunting). |
| `STRATA_Q4_OPT` | flag | `—` | rollback | cuda-hip, hip | AMD_HIP.md:695, AMD_HIP.md:696, AMD_HIP.md:730 | In a q4_lite build (Qwen4-35B-A3B, the qwen4exp engine) the qwen4-opt speed-ups of alesha-pro/Strata (fused 256x8 router, lfuse and the o... |
| `STRATA_Q4_PACK_FORCE` | flag | `—` | opt-in | sycl | — | Intel Arc (SYCL): the packed S8/S6 trunk copy (the fast dp4a / XMX layout, +2.3 GiB on Compact) is skipped when trunk + experts + the pac... |
| `STRATA_Q4_PACK_S8` | flag | `—` | opt-in | cuda-hip, hip | — | [int-oneeng-fix] architecture-branch switch (0.2.30 arch): off by default; STRATA_Q4_ARCH=1 turns it on (exact form unless lossy) |
| `STRATA_Q4_PF_GDN_TC` | int | `—` | default | cuda-hip, hip | — | strata-q4-lite: the prompt GDN scan on the matrix cores (CUDA sm_80+ f16x3 tensor-core scan; HIP gfx11 / gfx12 WMMA scan with the norm fu... |
| `STRATA_Q4_PF_I8` | int | `pf_default` | default | cuda-hip | — | strata-q4-lite prompt batches on the int8 tensor cores (routed experts + dense projections, two int8 activation slices). Default ON on CU... |
| `STRATA_Q4_PF_I8_DENSE` | int | `a` | opt-in | cuda-hip | — | strata-q4-lite: overrides STRATA_Q4_PF_I8 for the dense projections only (on HIP only the shared expert uses it; the trunk projections st... |
| `STRATA_Q4_PF_I8_DIR` | int | `—` | rollback | hip | — | strata-q4-lite on HIP gfx11 / gfx12: 0 runs the dense int8 GEMM on the shared-memory tile instead of the register-direct kernel (q4_moe_i... |
| `STRATA_Q4_PF_I8_DIRX` | int | `—` | rollback | hip | — | strata-q4-lite on HIP gfx11 / gfx12: 0 runs the routed experts of prompt batches on the shared-memory int8 tile instead of the register-d... |
| `STRATA_Q4_PF_I8_MOE` | int | `a` | opt-in | cuda-hip | — | strata-q4-lite: overrides STRATA_Q4_PF_I8 for the routed experts only (0 off, 1 two int8 slices, 2 one). |
| `STRATA_Q4_PF_I8_TRUNK` | int | `1` | rollback | cuda-hip, hip | — | strata-q4-lite on HIP gfx11 / gfx12 with STRATA_Q4_PF_I8 on: 0 keeps the trunk projections of prompt batches (GDN in / out, attention, hy... |
| `STRATA_Q4_PLD` | int | `—` | rollback | sycl | — | Intel Arc (SYCL) .strata: the MTP drafter also takes drafts from a lookup of the prompt (the last 16,384 prompt tokens) and the output so... |
| `STRATA_Q4_PLE_BATCH` | flag | `—` | opt-in | cuda-hip | — | [int-oneeng-fix] architecture-branch switch (0.2.30 arch): off by default; STRATA_Q4_ARCH=1 turns it on (exact form unless lossy) |
| `STRATA_Q4_PLE_BATCH_EXACT` | flag | `—` | opt-in | cuda-hip | — | [int-oneeng-fix] architecture-branch switch (0.2.30 arch): off by default (exact form of STRATA_Q4_PLE_BATCH) |
| `STRATA_Q4_PLE_SPEC_BATCH` | string | `—` | opt-in | cuda-hip | — | [int-oneeng-fix] architecture-branch switch (0.2.30 arch): off by default; STRATA_Q4_ARCH=1 turns it on (exact form unless lossy) |
| `STRATA_Q4_PROMPT_XMX` | flag | `—` | rollback | sycl | — | Intel Arc (SYCL), Xe2 (Battlemage) only: when STRATA_PROMPT_ATTN_XMX is not set, the strata-q4-lite port sets it to 1 once, so the prompt... |
| `STRATA_Q4_SCRATCH_ALIAS` | flag | `—` | opt-in | cuda-hip | — | [int-oneeng-fix] architecture-branch switch (0.2.30 arch): off by default; STRATA_Q4_ARCH=1 turns it on (exact form unless lossy) |
| `STRATA_Q4_SCRATCH_ALIAS_EXACT` | flag | `—` | opt-in | cuda-hip | — | [int-oneeng-fix] architecture-branch switch (0.2.30 arch): off by default (exact form of STRATA_Q4_SCRATCH_ALIAS) |
| `STRATA_Q4_SCREEN_AUTO` | flag | `—` | opt-in | cuda-hip | — | [int-oneeng-fix] architecture-branch switch (0.2.30 arch): off by default (=1 / =0 decides the MTP screen head; unset: on with the fast a... |
| `STRATA_Q4_SPECMOEOFF` | string | `—` | opt-in | cuda-hip | — | [int-oneeng-fix] architecture-branch switch (0.2.30 arch): off by default; STRATA_Q4_ARCH=1 turns it on (exact form unless lossy) (SpecMo... |
| `STRATA_Q4_SPECMOEOFF_EXACT` | flag | `—` | opt-in | cuda-hip | — | [int-oneeng-fix] architecture-branch switch (0.2.30 arch): off by default (exact form of STRATA_Q4_SPECMOEOFF) |
| `STRATA_Q4_SPEC_GPU` | flag | `—` | opt-in | cuda-hip | — | [int-oneeng-fix] architecture-branch switch (0.2.30 arch): off by default; STRATA_Q4_ARCH=1 turns it on (exact form unless lossy) |
| `STRATA_Q4_STAGE_PROF` | flag | `—` | opt-in | sycl | — | Intel Arc (SYCL) strata-q4-lite port, measurement only: STRATA_Q4_STAGE_PROF=1 prints a per-stage time profile of the prompt batches (and... |
| `STRATA_Q4_SUBLAYER_MEGA` | flag | `—` | opt-in | cuda-hip | — | [int-oneeng-fix] architecture-branch switch (0.2.30 arch): off by default |
| `STRATA_Q4_SUBLAYER_MEGA_EXACT` | string | `—` | opt-in | cuda-hip | — | [int-oneeng-fix] architecture-branch switch (0.2.30 arch): off by default (exact form of STRATA_Q4_SUBLAYER_MEGA) |
| `STRATA_Q4_TC_MIN_N` | int | `32` | rollback | cuda-hip, hip | — | strata-q4-lite on HIP gfx11 / gfx12: the batch size from which prompt batches use Ling's WMMA trunk GEMM (default 16); 0 turns it off (th... |
| `STRATA_Q4_TC_MODE` | int | `0` | default | cuda-hip | — | strata-q4-lite: activation split of the dense tensor-core GEMM: 0 = fp16 hi + lo (22 bits, default), 1 = three terms, 4 = fp16 activation... |
| `STRATA_Q4_TRUNK_1PASS` | int | `—` | rollback | sycl | — | Intel Arc (SYCL), Battlemage only: a 1-pass block-FP16 Xe2 XMX GEMM for the packed trunk matrices when a batch has N >= 16 rows (prompt r... |
| `STRATA_Q50_512_MIN` | int | `2` | default | cpu | — | [auto] tunable with a built-in default 2 (src/kernels/cpu/native_expert.cpp:658) |
| `STRATA_Q6K_CPASYNC` | int | `—` | default | cuda-hip | — | Coalesced 128-bit cp.async.cg Q6_K INT8 Tensor Core decode (T=1..64 all N) and prefill (BM=64 BN=64 XOR-swizzled) on desktop sm_120 (0 di... |
| `STRATA_Q6_PACKED` | flag | `—` | default | cuda-hip, sycl | RADEON_780M.md:86, STRIX_HALO.md:115 | [auto] on by default for some GPU architectures only (gfx1151 src/core/arch_defaults.cpp:79=1); opt-in elsewhere; the variable overrides it |
| `STRATA_Q6_PLANAR` | flag | `—` | opt-in | sycl | INTEL.md:541 | [auto] documented for users (docs/INTEL.md:397) |
| `STRATA_Q80_ROWS1` | flag | `—` | default | cuda-hip | DETAILS.md:1580, NVIDIA_V100.md:57, QWEN4_35B.md:482 | Q8_0 one-row kernel for decode; on for compute capability 12.0 cards, off elsewhere; bit-exact, decode +1.2% (RESULTS-BW-C.md); =0 is the... |
| `STRATA_Q8_GATHER_WIDE` | flag | `—` | opt-in | cuda | NVIDIA_V100.md:78, NVIDIA_V100.md:136 | [auto] documented for users (docs/NVIDIA_V100.md:65), 1 more |
| `STRATA_Q8_INPLACE` | flag | `—` | opt-in | cuda-hip | AMD_HIP.md:342, AMD_HIP.md:346, NVIDIA_V100.md:50 | PR #6529: zero-VRAM in-place Q8_0 dequantize-and-GEMV path for sm_70 |
| `STRATA_Q8_INPLACE_MIN_OUT` | int | `0` | opt-in | cuda-hip | NVIDIA_V100.md:69 | PR #6529: minimum output dimension threshold for STRATA_Q8_INPLACE |
| `STRATA_Q8_PACKED` | flag | `—` | default | cuda-hip, sycl | AMD_HIP.md:344, AMD_HIP.md:347, OLDER_GPUS.md:160 | [auto] on by default for some GPU architectures only (gfx1151 src/core/arch_defaults.cpp:78=1); opt-in elsewhere; the variable overrides it |
| `STRATA_Q8_SM60` | flag | `—` | opt-in | cuda, cuda-hip | OLDER_GPUS.md:25, OLDER_GPUS.md:136, OLDER_GPUS.md:160 | [auto] documented for users (docs/OLDER_GPUS.md:25), 4 more |
| `STRATA_Q8_SM60_EXACT` | flag | `—` | default | cuda | — | Default-on on Pascal sm_60 via nv_defaults: exact-order Q8_0 GEMV (PR #5438). |
| `STRATA_Q8_SMEM` | flag | `—` | default | cuda-hip | — | [reviewed] Coalesced SMEM-staged Q8_0 INT8 Tensor Core GEMM on sm_80+; set =0 to disable. [engine/src/kernels/cuda/dense_i8_tc.cu:2162] |
| `STRATA_Q8_V70` | int | `—` | opt-in | cuda-hip | NVIDIA_V100.md:80, OLDER_GPUS.md:283 | Volta (sm_70) and Turing (sm_75): the dense Q8_0 GEMV of 2-4 columns with its block loop unrolled (n_in a multiple of 1024), bitwise the ... |
| `STRATA_QFUSE` | flag | `—` | default | cuda-hip, sycl | QWEN4_35B.md:482, RADEON_780M.md:87, release-notes-0.2.7.md:52 | [auto] on by default for some GPU architectures only (gfx1151 src/core/arch_defaults.cpp:86=1); opt-in elsewhere; the variable overrides it |
| `STRATA_QFUSE_HC_LOCAL` | string | `—` | rollback | cuda-hip | — | [reviewed] =0 is the atomic tail of the previous HC kernel; local block-owned kernel is new path (0.1.43). [notes-143-amdk.md:102] |
| `STRATA_QSA_ATTN_BATCH64` | flag | `—` | opt-in | cuda-hip | — | Opt-in compact 64-slot QSA decode attention batching; off by default. FP8 pools retain the 8-slot path. |
| `STRATA_QSA_CLUSTER` | flag | `—` | opt-in | cuda-hip, sycl | DETAILS.md:1743 | [auto] documented for users (docs/DETAILS.md:1434) |
| `STRATA_QSA_DEC_FP16TC` | int | `-1` | rollback | cuda-hip | — | Rollback switch (=0) for Blackwell/Ada FP16 Tensor Core QSA decode attention kernel (default on). |
| `STRATA_QSA_EARLY_EXIT` | int | `—` | rollback | cuda-hip, sycl | — | [auto] described as on by default (code); rollback wording at code; name first appears in v0.1.40.1 |
| `STRATA_QSA_FUSE_NR` | flag | `—` | rollback | cuda-hip | — | [reviewed] STRATA_QSA_FUSE_NR default on; exact fusion with parity test. [notes-strix-pf.md:10] |
| `STRATA_QSA_K8V4_TC` | flag | `—` | opt-in | cuda-hip | — | [int-oneeng-fix] architecture-branch switch (0.2.30 arch): off by default (the old notes call it STRATA_QSA_PATTN_K8V4) |
| `STRATA_QSA_LSA_SCAN` | flag | `—` | opt-in | cuda-hip | — | [int-oneeng-fix] architecture-branch switch (0.2.30 arch): off by default; STRATA_Q4_ARCH=1 turns it on (exact form unless lossy) (QSA LS... |
| `STRATA_QSA_LSA_SCAN_EXACT` | string | `—` | opt-in | cuda-hip | — | [int-oneeng-fix] architecture-branch switch (0.2.30 arch): off by default (exact form of STRATA_QSA_LSA_SCAN) |
| `STRATA_QSA_PA_V3` | flag | `—` | opt-in | cuda-hip | DETAILS.md:1634 | CUDA sm_80+ G=8 FP16-KV QSA prompt attention v3 with the fused gate epilogue: 1 = Ozaki, 2 = fast single FP16; unset / 0 = the released p... |
| `STRATA_QSA_ROWS` | string | `—` | default | cuda-hip | DETAILS.md:1349, DETAILS.md:1579, DETAILS.md:1832 | [auto] on by default for some GPU architectures only (sm_86 src/core/nv_defaults.cpp:38=1); opt-in elsewhere; the variable overrides it |
| `STRATA_QSA_SCORES_TRANSPOSED` | string | `—` | opt-in | sycl | INTEL.md:708 | Opt-in (=1), off by default: transposed indexer block-score layout in QSA decode verify windows (engine/sycl/src/kernels/cuda/native_qsa_... |
| `STRATA_QSA_SLOTS` | flag | `—` | default | cuda-hip | BATCHING.md:148, BATCHING.md:644 | the engine's own default (the parallel-request stack, bit-exact, QUAL-PAR): on with 2 or more batch slots on Linux CUDA (arch_defaults.cp... |
| `STRATA_QSA_SPLIT_ATTN` | int | `1` | opt-in | cuda-hip | DETAILS.md:1353, DETAILS.md:1832 | [auto] documented for users (docs/DETAILS.md:1114), 1 more |
| `STRATA_QSA_SPLIT_FUSE_Q8` | flag | `—` | rollback | cuda-hip | — | Fuse QSA output gate + Q8_1 quantization directly into split decode attention merge when STRATA_QSA_SPLIT_ATTN>0 (default on under split ... |
| `STRATA_QSA_SPLIT_MAX_SP` | int | `32` | opt-in | cuda-hip | — | Override maximum split-K partitions for split QSA decode attention (STRATA_QSA_SPLIT_ATTN=1\|2; default auto up to 32). |
| `STRATA_QSA_TOPK_SCAN` | string | `—` | opt-in | sycl | INTEL.md:707 | Opt-in (=1), off by default: parallel sub-group scan QSA top-k cell selection in decode verify windows (engine/sycl/src/kernels/cuda/qsa_... |
| `STRATA_QSA_VERIFY_SHARE` | flag | `—` | opt-in | cuda-hip | — | [int-oneeng-fix] architecture-branch switch (0.2.30 arch): off by default (QSA verify-share in strata-q4-lite) |
| `STRATA_QSA_VERIFY_SHARE_EXACT` | string | `—` | opt-in | cuda-hip | — | [int-oneeng-fix] architecture-branch switch (0.2.30 arch): off by default (exact form of STRATA_QSA_VERIFY_SHARE) |
| `STRATA_QSA_WARD_LSA` | string | `—` | opt-in | cuda-hip | — | [int-oneeng-fix] architecture-branch switch (0.2.30 arch): off by default (the old notes call it STRATA_QSA_LSA_SEMANTIC) |
| `STRATA_QSA_WARD_LSA_EXACT` | string | `—` | opt-in | cuda-hip | — | [int-oneeng-fix] architecture-branch switch (0.2.30 arch): off by default (exact form of STRATA_QSA_WARD_LSA) |
| `STRATA_QUEUE_PROFILING` | flag | `—` | opt-in | sycl | — | Opt-in SYCL queue profiling telemetry (in engine/sycl/include/dpct/device.hpp). |
| `STRATA_R9700_Q4` | string | `—` | rollback | cuda-hip | — | Main strata engine on a validated Radeon AI PRO R9700 (gfx1201, discrete, >=30 GiB, 64 CUs / 32 WGPs): unset = EXACT by default (greedy i... |
| `STRATA_R9700_Q4_EXACT` | string | `—` | opt-in | cuda-hip | — | R9700 exact mode. Main strata: the default already (STRATA_R9700_Q4 unset); with STRATA_R9700_Q4=1 it picks exact instead of fast; on its... |
| `STRATA_RAM_ADAPT` | int | `0` | opt-in | cuda-hip | DETAILS.md:277, DETAILS.md:1587, DETAILS.md:1792 | [reviewed] Documented option; =8 slower pp (0.838) in A/B so not default. [notes-145-pp-cache.md:57] |
| `STRATA_RAM_KEEP_GIB` | float | `—` | opt-in | cuda-hip | AMD_HIP.md:167, AMD_HIP.md:169, DETAILS.md:931 | [reviewed] Documented; app passes it for the work-profile RAM reserve. [docs/DETAILS.md:764] |
| `STRATA_RDNA23` | string | `—` | opt-in | cuda-hip | AMD_HIP.md:641, AMD_HIP.md:643, AMD_HIP.md:657 | =1 (exactly) turns on the RX 7900 XT (gfx1100) / RX 6700 XT (gfx1031) speed path, strata and strata-q4-lite; any other card prints one re... |
| `STRATA_RDNA23_CPU_MOE` | flag | `—` | rollback | cuda-hip | AMD_HIP.md:673 | q4lite, under STRATA_RDNA23=1: =0 turns off the hybrid CPU / GPU experts (AVX-512 pool for the RAM experts of short chunks); docs/AMD_HIP.md |
| `STRATA_RDNA23_EXACT` | string | `—` | opt-in | cuda-hip | AMD_HIP.md:657, AMD_HIP.md:715, AMD_HIP.md:718 | with STRATA_RDNA23=1: only the parts meant to keep the switch-off bits. Same greedy answers and golden top-1 / KL inside the band, NOT bi... |
| `STRATA_RDNA23_FORCE_7900_SHARE` | flag | `—` | opt-in | cuda-hip | AMD_HIP.md:687 | strata HIP, under STRATA_RDNA23=1: =1 arms the CPU prompt share on the RX 7900 XT too; docs/AMD_HIP.md |
| `STRATA_RDNA23_HC` | flag | `—` | rollback | cuda-hip | AMD_HIP.md:675 | q4lite, under STRATA_RDNA23=1: =0 turns off the fused 8-bit hyper-connection decode read; docs/AMD_HIP.md |
| `STRATA_RDNA23_KEEP_PCIE` | flag | `—` | rollback | cuda-hip | AMD_HIP.md:689, AMD_HIP.md:721 | strata HIP, under STRATA_RDNA23=1 without EXACT: set (any value) keeps the default --pcie-frac instead of 0; docs/AMD_HIP.md |
| `STRATA_RDNA23_LOOKUP` | int | `3` | opt-in | cuda-hip | AMD_HIP.md:678 | q4lite, under STRATA_RDNA23=1 with the drafter and no --lookup: lookup minimum match (default 3); 0 keeps the --lookup default; docs/AMD_... |
| `STRATA_RDNA23_MTP` | flag | `—` | rollback | cuda-hip | AMD_HIP.md:676 | q4lite, under STRATA_RDNA23=1: =0 turns off the RDNA23 drafter settings (eager verify windows, SPEC_K, LOOKUP); docs/AMD_HIP.md |
| `STRATA_RDNA23_MTP_SUB` | flag | `—` | opt-in | cuda-hip | AMD_HIP.md:691 | strata, under STRATA_RDNA23=1: =1 takes the drafter's reduced vocabulary under EXACT too (on by default without EXACT); docs/AMD_HIP.md |
| `STRATA_RDNA23_NO_I8_CPU` | flag | `—` | rollback | cuda-hip | AMD_HIP.md:688 | strata, under STRATA_RDNA23=1: =1 turns off the int8 CPU expert pairs of the CPU prompt share (under EXACT they run only for chunks of 15... |
| `STRATA_RDNA23_NO_MTP_SUB` | flag | `—` | rollback | cuda-hip | AMD_HIP.md:692, AMD_HIP.md:722 | strata, under STRATA_RDNA23=1: set (any value) turns off the drafter's reduced vocabulary; docs/AMD_HIP.md |
| `STRATA_RDNA23_NO_PF_SHARE` | flag | `—` | rollback | cuda-hip | AMD_HIP.md:652, AMD_HIP.md:686 | strata HIP, under STRATA_RDNA23=1: =1 does not arm the CPU prompt share on the RX 6700 XT; docs/AMD_HIP.md |
| `STRATA_RDNA23_NO_PLE_MMAP` | flag | `—` | rollback | cuda-hip | AMD_HIP.md:684 | q4lite, under STRATA_RDNA23=1: set (any value) reads the n-gram table as without the switch instead of mapping it; docs/AMD_HIP.md |
| `STRATA_RDNA23_PF_DIRECT` | flag | `—` | rollback | cuda-hip | AMD_HIP.md:679 | q4lite, under STRATA_RDNA23=1 on the RX 7900 XT: =0 turns off the direct code-list prompt experts; docs/AMD_HIP.md |
| `STRATA_RDNA23_PF_HEADROOM_MB` | int | `128` | opt-in | cuda-hip | AMD_HIP.md:682 | q4lite, under STRATA_RDNA23=1: VRAM the prompt stage buffer leaves free when the card is short (default 128, at least 64); docs/AMD_HIP.md |
| `STRATA_RDNA23_PF_STAGE` | flag | `—` | rollback | cuda-hip | AMD_HIP.md:680 | q4lite, under STRATA_RDNA23=1: =0 turns off the VRAM stage buffer for prompt experts that live in RAM; docs/AMD_HIP.md |
| `STRATA_RDNA23_PF_STAGE_MB` | int | `160` | opt-in | cuda-hip | AMD_HIP.md:681 | q4lite, under STRATA_RDNA23=1: size of the prompt stage buffer in MiB (default 160, at least 32); q4_main.cpp adds it to the VRAM reserve... |
| `STRATA_RDNA23_PLE_QD` | int | `—` | opt-in | cuda-hip | AMD_HIP.md:693 | strata HIP, under STRATA_RDNA23=1: n-gram table reads in flight (1..1024; default 256 when --ple-inflight was not given); docs/AMD_HIP.md |
| `STRATA_RDNA23_RDNA2_PF` | flag | `—` | rollback | cuda-hip | AMD_HIP.md:683 | q4lite, under STRATA_RDNA23=1 on the RX 6700 XT: =0 turns off the RDNA2 prompt kernels for chunks of 16+ tokens (the lossy parts are off ... |
| `STRATA_RDNA23_SELFTEST` | flag | `—` | opt-in | cuda-hip | AMD_HIP.md:685 | q4lite: =1 (or --rdna23-selftest) prints the CPU pool self-test (AVX-512 pool against the scalar CPU expert, bit for bit; the GPU is not ... |
| `STRATA_RDNA23_SPEC` | int | `—` | opt-in | cuda-hip | AMD_HIP.md:690 | strata HIP, under STRATA_RDNA23=1 with --mtp: draft length (2 up to the verify width; default --spec); docs/AMD_HIP.md |
| `STRATA_RDNA23_SPEC_K` | int | `—` | opt-in | cuda-hip | AMD_HIP.md:677 | q4lite, under STRATA_RDNA23=1 with the drafter: draft length 1..8 (default --spec, 3 for --spec 2 when experts live in RAM); docs/AMD_HIP.md |
| `STRATA_RDNA23_THREADS` | int | `—` | opt-in | cuda-hip | AMD_HIP.md:674 | q4lite, under STRATA_RDNA23=1: threads of the AVX-512 CPU expert pool (default physical cores, at most 16; 1..64); docs/AMD_HIP.md |
| `STRATA_RDNA2_PERF` | int | `—` | default | cuda-hip | — | #9688: on a discrete gfx103x card. Unset: nine decode settings are the default (STRATA_HIP_EXP8, ADAPT_OVERLAP, SH_STREAM, SIDE_MIXER=2, ... |
| `STRATA_RDNA2_SGEMM` | int | `0` | opt-in | cuda-hip, hip | AMD_HIP.md:588, AMD_HIP.md:997, README.md:59 | [reviewed] Documented =1 / =all GEMM in FP32 for RDNA2. [docs/AMD_HIP.md:516] |
| `STRATA_RDNA_KQ_ALL` | flag | `—` | rollback | cuda-hip | — | default on in engine/src/kernels/cuda/rdna_mmvq.cu:402,406; =0 rolls back RDNA K-quant all-format fast decode |
| `STRATA_RDNA_Q6K` | flag | `—` | opt-in | cuda-hip | — | RDNA Q6_K MMVQ kernel override in engine/src/kernels/cuda/rdna_mmvq.cu:374 |
| `STRATA_RDNA_Q80_WMMA` | flag | `—` | opt-in | cuda-hip | — | RDNA Q8_0 WMMA decode/verify override in engine/src/kernels/cuda/rdna_mmvq.cu:458 |
| `STRATA_READ_AHEAD` | int | `—` | default | cuda-hip | DETAILS.md:331, TROUBLESHOOTING.md:120 | [reviewed] READ_AHEAD=0 turns read-ahead off; on by default. [split145/v1/docs/TROUBLESHOOTING.md:65] |
| `STRATA_REMOTE_SPIN` | flag | `—` | rollback | cuda, hip, sycl | — | [auto] on unless set to 0 (src/core/remote_experts.cpp:87); rollback wording at code; name first appears in v0.1.40.1 |
| `STRATA_REMOTE_ZEROCOPY` | flag | `—` | default | cuda-hip, sycl | — | [auto] on unless set to 0 (src/core/remote_experts.cpp:235) |
| `STRATA_REPEATABLE` | int | `—` | opt-in | cuda-hip | — | Opt-in (owner 2026-12-17: stays opt-in): same answer for a single chat on the same card, whatever the RAM state; parallel chats can still... |
| `STRATA_RESIDENT_HEADROOM_GIB` | float | `—` | opt-in | cuda-hip, sycl | AMD_HIP.md:290, DETAILS.md:271, DETAILS.md:937 | [auto] documented for users (docs/AMD_HIP.md:263), 3 more |
| `STRATA_RESIDENT_PIN` | flag | `—` | rollback | cuda-hip, sycl | DETAILS.md:286, DETAILS.md:942, TROUBLESHOOTING.md:276 | [auto] described as on by default (code); rollback wording at code; name first appears in v0.1.40.1 |
| `STRATA_RESIDENT_PLAN_FAST` | flag | `—` | opt-in | cuda-hip | — | Opt-in expert-indexed CUDA resident_plan kernel: 0 legacy (default), 1 exact legacy group order, 2 hot-first LPT order (bitwise MoE output). |
| `STRATA_RING_BYTES` | flag | `—` | rollback | cuda-hip, sycl | DETAILS.md:1693, DETAILS.md:1888, README.md:262 | [auto] on unless set to 0 (src/prefill/prefill.cpp:410); rollback wording at code; name first appears in v0.1.40.1 |
| `STRATA_ROCBLAS_TUNING` | flag | `—` | opt-in | hip | AMD_HIP.md:589, AMD_HIP.md:874, AMD_HIP.md:877 | [auto] documented for users (docs/AMD_HIP.md:517), 3 more |
| `STRATA_ROCBLAS_VERBOSE` | string | `—` | opt-in | hip | AMD_HIP.md:875, README.md:45 | [auto] documented for users (docs/AMD_HIP.md:679) |
| `STRATA_ROPE_TABLE_SKIP` | flag | `—` | opt-in | cuda-hip | — | [checked] opt-in: omits QsaState RoPE cos/sin table allocation (64 MiB at 262K, 256 MiB at 1M) when native rope and native QSA indexer ar... |
| `STRATA_ROUTER_FUSED` | int | `—` | opt-in | cuda-hip | — | Opt-in 0-ULP single-launch 65-CTA fused BF16 router GEMV (+ shared-expert gate aux CTA) + top-8 (+ optional all-resident deterministic pl... |
| `STRATA_ROUTER_WIDE` | flag | `—` | opt-in | cuda-hip | — | Opt-in single-launch bit-exact FP32 16-col grid-tiled wide BF16 projection for T=17..64 on W64 builds; default off (preserves BF16 TC/DSM... |
| `STRATA_ROUTE_PER_TOKEN` | flag | `—` | opt-in | cuda-hip, sycl | AMD_HIP.md:772 | [auto] documented for users (docs/AMD_HIP.md:586) |
| `STRATA_ROUTE_PRIOR` | string | `0.0` | opt-in | cuda-hip, sycl | DETAILS.md:1335, DETAILS.md:1614, DETAILS.md:1829 | [auto] offered as a user switch (strata_control/speed_switches.py:43) |
| `STRATA_ROUTE_RESIDENT` | flag | `—` | opt-in | cuda-hip | DETAILS.md:1335 | [reviewed] "shipped, opt-in": stays opt-in. [phaseA-tests/cuda-route-kl.md:201] |
| `STRATA_ROUTE_RESIDENT_MTP` | int | `—` | opt-in | cuda-hip | DETAILS.md:1335 | [reviewed] Documented routing change, off by default; lab says not faster ("not recommended"). [docs/DETAILS.md:1096] |
| `STRATA_ROUTE_TAIL_RENORM` | string | `—` | opt-in | cuda-hip | — | opt-in router tail renormalization mode in engine/src/core/verify.cpp:1536 |
| `STRATA_ROUTE_TAIL_SKIP` | string | `—` | default | cuda-hip | DETAILS.md:1271, DETAILS.md:1282, DETAILS.md:1286 | [auto] on unless set to 0 (src/core/expert_source.cpp:4878) |
| `STRATA_ROUTE_W64` | flag | `—` | default | cuda-hip | — | [reviewed] Enable fused 256x8 router + exact 64-bin LPT descending-count resident plan for wide-64 decode windows (n_tok=9..64, q4_lite a... |
| `STRATA_RTX30_LAZY_HEADROOM_MIB` | string | `—` | default | cuda-hip | — | part of the RTX 30 (sm_86) path: read only when STRATA_RTX30_Q4 or STRATA_RTX30_Q4_EXACT is active on a discrete sm_86 card; MiB of late-... |
| `STRATA_RTX30_LAZY_MODULES` | string | `—` | default | cuda-hip | — | part of the RTX 30 (sm_86) path: read only when STRATA_RTX30_Q4 or STRATA_RTX30_Q4_EXACT is active on a discrete sm_86 card; CUDA_MODULE_... |
| `STRATA_RTX30_Q4` | string | `—` | opt-in | cuda-hip | — | Fast mode of the RTX 30 (sm_86) path: everything EXACT does plus calibrated speculative-window sizing, W64 all-tensor-core MoE, device hi... |
| `STRATA_RTX30_Q4_DEVHITS` | string | `—` | opt-in | cuda | — | part of the RTX 30 (sm_86) path: read only when STRATA_RTX30_Q4 or STRATA_RTX30_Q4_EXACT is active on a discrete sm_86 card; STRATA_VERIF... |
| `STRATA_RTX30_Q4_EXACT` | flag | `—` | default | cuda-hip | — | EXACT mode of the RTX 30 (sm_86) path: the same kernels' arithmetic as stock (bit-identical at an equal expert set; with the auto expert ... |
| `STRATA_RTX30_Q4_GAP_BUDGET_MS` | string | `—` | default | cuda-hip | — | part of the RTX 30 (sm_86) path: read only when STRATA_RTX30_Q4 or STRATA_RTX30_Q4_EXACT is active on a discrete sm_86 card; decode-first... |
| `STRATA_RTX30_Q4_GDN_BV8` | string | `—` | opt-in | cuda-hip | — | part of the RTX 30 (sm_86) path: read only when STRATA_RTX30_Q4 or STRATA_RTX30_Q4_EXACT is active on a discrete sm_86 card; GDN batched-... |
| `STRATA_RTX30_Q4_GDN_PIPE` | string | `—` | default | cuda-hip | — | part of the RTX 30 (sm_86) path: read only when STRATA_RTX30_Q4 or STRATA_RTX30_Q4_EXACT is active on a discrete sm_86 card; GDN pipeline... |
| `STRATA_RTX30_Q4_GDN_RECOV_MS` | float | `—` | opt-in | cuda-hip | — | part of the RTX 30 (sm_86) path: read only when STRATA_RTX30_Q4 or STRATA_RTX30_Q4_EXACT is active on a discrete sm_86 card; GDN recovery... |
| `STRATA_RTX30_Q4_HYST` | float | `—` | opt-in | cuda-hip | — | part of the RTX 30 (sm_86) path: read only when STRATA_RTX30_Q4 or STRATA_RTX30_Q4_EXACT is active on a discrete sm_86 card; hysteresis o... |
| `STRATA_RTX30_Q4_LM` | string | `—` | opt-in | cuda-hip | — | part of the RTX 30 (sm_86) path: read only when STRATA_RTX30_Q4 or STRATA_RTX30_Q4_EXACT is active on a discrete sm_86 card; layer-major ... |
| `STRATA_RTX30_Q4_LM_BELOW` | flag | `—` | opt-in | cuda-hip | — | part of the RTX 30 (sm_86) path: read only when STRATA_RTX30_Q4 or STRATA_RTX30_Q4_EXACT is active on a discrete sm_86 card; chunk size b... |
| `STRATA_RTX30_Q4_LM_T` | flag | `—` | opt-in | cuda-hip | — | part of the RTX 30 (sm_86) path: read only when STRATA_RTX30_Q4 or STRATA_RTX30_Q4_EXACT is active on a discrete sm_86 card; sub-chunk si... |
| `STRATA_RTX30_Q4_MAX_DPEND_POOL` | string | `—` | default | cuda-hip | — | part of the RTX 30 (sm_86) path: read only when STRATA_RTX30_Q4 or STRATA_RTX30_Q4_EXACT is active on a discrete sm_86 card; size of the ... |
| `STRATA_RTX30_Q4_MMVQ_IL58` | string | `—` | default | cuda-hip | — | part of the RTX 30 (sm_86) path: read only when STRATA_RTX30_Q4 or STRATA_RTX30_Q4_EXACT is active on a discrete sm_86 card; the sm_86 in... |
| `STRATA_RTX30_Q4_MMVQ_PF` | flag | `—` | default | cuda-hip | — | part of the RTX 30 (sm_86) path: read only when STRATA_RTX30_Q4 or STRATA_RTX30_Q4_EXACT is active on a discrete sm_86 card; Q6_K hoisted... |
| `STRATA_RTX30_Q4_SPEC_EV` | flag | `—` | opt-in | cuda-hip | — | part of the RTX 30 (sm_86) path: read only when STRATA_RTX30_Q4 or STRATA_RTX30_Q4_EXACT is active on a discrete sm_86 card; calibrated c... |
| `STRATA_RTX30_Q4_STAGE_MIB` | string | `—` | opt-in | cuda-hip | — | part of the RTX 30 (sm_86) path: read only when STRATA_RTX30_Q4 or STRATA_RTX30_Q4_EXACT is active on a discrete sm_86 card; size in MiB ... |
| `STRATA_RTX30_Q4_STAGE_NBUF` | string | `—` | opt-in | cuda-hip | — | part of the RTX 30 (sm_86) path: read only when STRATA_RTX30_Q4 or STRATA_RTX30_Q4_EXACT is active on a discrete sm_86 card; number of ho... |
| `STRATA_RTX30_SYNC_WARM` | string | `—` | default | cuda-hip | — | part of the RTX 30 (sm_86) path: read only when STRATA_RTX30_Q4 or STRATA_RTX30_Q4_EXACT is active on a discrete sm_86 card; run the cuBL... |
| `STRATA_S2_SWIGLU_Q8` | flag | `—` | rollback | cuda-hip, sycl | — | [auto] on unless set to 0 (src/kernels/cuda/s2_expert_grouped.cu:595); rollback wording at code; name first appears in v0.1.40.1 |
| `STRATA_SCORES_HALVE` | int | `-1` | opt-in | cuda-hip | DETAILS.md:1417, DETAILS.md:1580, NVIDIA_V100.md:57 | [auto] documented for users (docs/DETAILS.md:1155) |
| `STRATA_SCORES_THREAD` | flag | `-1` | rollback | cuda-hip | AMD_HIP.md:331, AMD_HIP.md:390, AMD_HIP.md:391 | [reviewed] On by default for gfx12; =0 turns it off. [src/kernels/cuda/qsa_select.cu:2130] |
| `STRATA_SCORES_THREAD_TRACE` | flag | `—` | opt-in | cuda-hip | AMD_HIP.md:393, README.md:34 | [auto] documented for users (docs/AMD_HIP.md:354) |
| `STRATA_SELECT_F16` | flag | `—` | opt-in | cuda-hip | DETAILS.md:1634 | QSA block scorer tensor-core mode (sm_80+): unset / 0 = 3xTF32 (0.1.75.1), 1 = FP16, 2 = BF16, 3 = 22-bit Ozaki 3xFP16. 3 is not bit-exac... |
| `STRATA_SELECT_LONG` | flag | `—` | opt-in | cuda-hip | DETAILS.md:1434, DETAILS.md:1580, NVIDIA_V100.md:57 | [auto] documented for users (docs/OLDER_GPUS.md:183), 1 more |
| `STRATA_SELECT_LONG_AT` | int | `—` | opt-in | cuda-hip | DETAILS.md:1435, OLDER_GPUS.md:185 | [auto] documented for users (docs/OLDER_GPUS.md:184) |
| `STRATA_SELECT_OLD` | flag | `—` | rollback | cuda-hip, sycl | — | [reviewed] Old warp kernel kept via =1 behind new tensor-core selection; used to perturb baselines. [src/prefill/prefill.cpp:4421] |
| `STRATA_SELECT_SIMT` | flag | `—` | opt-in | cuda-hip, hip | AMD_HIP.md:590, AMD_HIP.md:904, AMD_HIP.md:999 | [auto] documented for users (docs/AMD_HIP.md:518), 5 more |
| `STRATA_SELECT_TC_V2` | flag | `—` | opt-in | cuda-hip | DETAILS.md:1629 | V2 3xTF32 tensor-core QSA block scorer (sm_80+, claimed bit-exact): 1 on, 0 = block_scores_tc_kernel. Unset: off (0.1.75.1) unless the #8... |
| `STRATA_SELECT_TWO_PASS` | flag | `—` | default | cuda-hip, hip, metal, sycl | DETAILS.md:1363 | [auto] on unless set to 0 (src/kernels/qsa_two_pass_parity.cpp:195) |
| `STRATA_SELECT_TWO_PASS_CHECK` | flag | `—` | opt-in | cuda-hip | DETAILS.md:1370 | [auto] documented for users (docs/DETAILS.md:1131) |
| `STRATA_SELECT_TWO_PASS_MIN` | int | `—` | opt-in | cuda-hip | DETAILS.md:1369 | [auto] documented for users (docs/DETAILS.md:1130) |
| `STRATA_SELECT_WMMA` | flag | `—` | default | cuda-hip, hip, sycl | AMD_HIP.md:332, AMD_HIP.md:519, RADEON_780M.md:92 | [auto] on by default for some GPU architectures only (? src/core/arch_defaults.cpp:166=1; gfx1151 (Windows) src/core/arch_defaults.cpp:17... |
| `STRATA_SELECT_XMX` | flag | `—` | opt-in | sycl | INTEL.md:701 | Opt-in (=1), off by default: XMX joint_matrix QSA block-score GEMM in prompt sparse selection (engine/sycl/src/kernels/cuda/qsa_select.dp... |
| `STRATA_SERVE_STOP_BOUND` | string | `—` | default | cuda-hip | — | [auto] on unless set to 0 (src/program/generate.cpp:18078) |
| `STRATA_SHARED_KV_CELLS` | int | `—` | opt-in | cuda-hip, sycl | — | Opt-in consolidated PR #9141 switch (STRATA_SHARED_KV_CELLS) |
| `STRATA_SHARED_KV_POOL` | flag | `—` | opt-in | cuda-hip, sycl | — | Opt-in consolidated PR #9141 switch (STRATA_SHARED_KV_POOL) |
| `STRATA_SH_FORK_LATE` | flag | `—` | default | cuda-hip, sycl | AMD_HIP.md:303 | [auto] on unless set to 0 (src/core/verify.cpp:2184) |
| `STRATA_SH_STREAM` | flag | `—` | default | cuda-hip, sycl | AMD_HIP.md:297, AMD_HIP.md:302, AMD_HIP.md:315 | [auto] on by default for some GPU architectures only (gfx1151 src/core/arch_defaults.cpp:88=1); opt-in elsewhere; the variable overrides it |
| `STRATA_SH_W64_TC` | string | `—` | default | cuda-hip | — | On desktop sm_120 (W64): fused 2-launch Q8_0 INT8-TC shared expert (Stage 1 fuses gate+up+SwiGLU+Q8_1 + optional BF16 scalar gate dot and... |
| `STRATA_SIDE_MIXER` | int | `-1` | default | cuda-hip | DETAILS.md:1351, DETAILS.md:1579, DETAILS.md:1580 | [auto] on by default for some GPU architectures only (sm_86 src/core/nv_defaults.cpp:34=2; sm_60 src/core/nv_defaults.cpp:47=2; sm_121 sr... |
| `STRATA_SLOT_CKPT_CARRY_MIB` | int | `—` | opt-in | cuda-hip | — | Override per-slot checkpoint carry memory budget in MiB. |
| `STRATA_SLOT_CKPT_CHAIN_MIB` | int | `—` | opt-in | cuda-hip | — | Override per-slot checkpoint chain memory budget in MiB. |
| `STRATA_SLOT_CKPT_MOVE` | flag | `—` | default | cuda-hip | BATCHING.md:143 | the engine's own default (the parallel-request stack, bit-exact, QUAL-PAR): on with 2 or more batch slots on Linux CUDA (arch_defaults.cp... |
| `STRATA_SLOT_COPY_BATCHSYNC` | flag | `—` | default | cuda-hip | BATCHING.md:142 | the engine's own default (the parallel-request stack, bit-exact, QUAL-PAR): on with 2 or more batch slots on Linux CUDA (arch_defaults.cp... |
| `STRATA_SLOT_COPY_DIRECT` | flag | `—` | default | cuda-hip | BATCHING.md:141, BATCHING.md:644 | the engine's own default (the parallel-request stack, bit-exact, QUAL-PAR): on with 2 or more batch slots on Linux CUDA (arch_defaults.cp... |
| `STRATA_SLOT_GDN_ELASTIC` | string | `—` | opt-in | cuda | — |  |
| `STRATA_SLOT_KV_ELASTIC` | string | `—` | opt-in | cuda-hip | — | Opt-in consolidated PR #9141 switch (STRATA_SLOT_KV_ELASTIC) |
| `STRATA_SLOT_SLIM` | flag | `—` | opt-in | cuda-hip, sycl | — | Opt-in consolidated PR #9141 switch (STRATA_SLOT_SLIM) |
| `STRATA_SM120_5070` | string | `—` | opt-in | cuda-hip | DETAILS.md:1623 | 1 = the desktop RTX 5070 12 GB (46-50 SMs, 11-13 GiB) takes the #8211 parts (engine/include/strata/core/nv8211.hpp); unset: the released ... |
| `STRATA_SM120_PERF` | flag | `—` | rollback | cuda, cuda-hip | DETAILS.md:1582, DETAILS.md:1623, DETAILS.md:1628 | 0 = compute capability 12.0 turns off the released sm_120 bundle of nv_defaults (as in 0.1.75.1: this is NOT the 0.1.75.1 path, which kee... |
| `STRATA_SM120_UNMEASURED` | flag | `—` | opt-in | cuda-hip | DETAILS.md:1624 | 1 = a compute capability 12.0 card outside the measured desktop SKUs (RTX 50 laptops, 5070 Ti, 5060 / 5060 Ti, RTX PRO 4000/5000; also th... |
| `STRATA_SM121_PERF` | int | `—` | rollback | cuda, cuda-hip | DETAILS.md:1583, DETAILS.md:1625, DGX_SPARK_LINUX.md:87 | 0 = compute capability 12.1 (GB10, DGX Spark) turns off its released nv_defaults set (docs/DGX_SPARK_LINUX.md). 1 =1 also turns on the #8... |
| `STRATA_SM60_PERF` | string | `—` | rollback | cuda-hip | DETAILS.md:1581, DETAILS.md:1626, OLDER_GPUS.md:135 | 0 = Pascal turns off its released nv_defaults bundle (docs/OLDER_GPUS.md). 1 =1 also turns on the #8211 parts (engine/include/strata/core... |
| `STRATA_SM60_TABLE` | int | `—` | rollback | cuda-hip | OLDER_GPUS.md:219 | [reviewed] Mode 8 on by default for GP100; SM60_TABLE=0 keeps the CUDA layout (0.1.43). [docs/OLDER_GPUS.md:229] |
| `STRATA_SM70_PERF` | string | `—` | rollback | cuda-hip | DETAILS.md:1580, DETAILS.md:1625, NVIDIA_V100.md:55 | PR #6529: 0 = Volta sm_70 turns off its released nv_defaults bundle. 1 =1 also turns on the #8211 parts (engine/include/strata/core/nv821... |
| `STRATA_SM70_TABLE` | int | `—` | opt-in | cuda-hip | COMMUNITY_BENCHMARKS.md:87, DETAILS.md:1580, NVIDIA_V100.md:49 | [auto] documented for users (docs/COMMUNITY_BENCHMARKS.md:40), 2 more |
| `STRATA_SM75_PERF` | string | `—` | rollback | cuda, cuda-hip | DETAILS.md:1416 | The bitwise Turing (sm_75) kernel series is on by default for compute capability 7.5; =0 turns it off (0.2.22 default). No measured chang... |
| `STRATA_SM86_DOWN_WS` | int | `0` | opt-in | cuda-hip | — | Opt-in zero-spill sm_86 down kernels for n_ff=640 (#6581: 1/6=IQ4_NL+Q2_0, 5=Q2_0 only, 0=off). |
| `STRATA_SM86_PERF` | string | `—` | rollback | cuda, cuda-hip | DETAILS.md:1579, DETAILS.md:1625, release-notes-0.2.0.md:55 | 0 = Ampere sm_86 turns off its released nv_defaults bundle. 1 =1 also turns on the #8211 parts (engine/include/strata/core/nv8211.hpp, op... |
| `STRATA_SM89_PERF` | string | `—` | opt-in | cuda-hip | DETAILS.md:1625 | Ada (compute capability 8.9, RTX 40): 1 =1 also turns on the #8211 parts (engine/include/strata/core/nv8211.hpp, opt-in) on 8.9; =0 keeps... |
| `STRATA_SMALL_UNR` | int | `—` | default | cuda-hip | DETAILS.md:1580, DGX_SPARK_LINUX.md:125, NVIDIA_V100.md:57 | [auto] on by default for some GPU architectures only (gfx12 src/core/arch_defaults.cpp:58=3; gfx1151 (Windows) src/core/arch_defaults.cpp... |
| `STRATA_SNAPSHOT_FULL_CAPTURE` | flag | `—` | default | cuda, cuda-hip, sycl | DETAILS.md:950 | [auto] on unless set to 0 (src/program/generate.cpp:16518) |
| `STRATA_SOLO_DF2_DEFER` | flag | `—` | opt-in | cuda-hip | DETAILS.md:1632 | Defer DFlash2 context updates across consecutive solo suffix-draft rounds (up to 2000 rows): 1 on, 0 = flush every round; never on Metal.... |
| `STRATA_SPEC_ADAPT_EVERY` | string | `—` | default | cuda-hip | — | [auto] on by default for some GPU architectures only (sm_86 src/core/nv_defaults.cpp:156=2); opt-in elsewhere; the variable overrides it |
| `STRATA_SPEC_ADAPT_WARM` | int | `0` | default | cuda-hip | — | [auto] on by default for some GPU architectures only (sm_86 src/core/nv_defaults.cpp:156=200); opt-in elsewhere; the variable overrides it |
| `STRATA_SPEC_COST` | flag | `—` | default | cuda-hip | DETAILS.md:698, DGX_SPARK_LINUX.md:117, DGX_SPARK_LINUX.md:141 | [auto] on by default for some GPU architectures only (sm_121 src/core/nv_defaults.cpp:80=1); opt-in elsewhere; the variable overrides it |
| `STRATA_SPEC_COUPLED` | flag | `—` | opt-in | cuda-hip, sycl | DETAILS.md:672, DETAILS.md:1846, DETAILS.md:1847 | [reviewed] Opt-in sampled drafting documented in release notes. [release-v0.1.40.2.md:24] |
| `STRATA_SPEC_FIXED` | flag | `—` | opt-in | cuda-hip | DETERMINISTIC.md:17 | repeatable output: =1 fixes the draft policy's window costs (no measured round time changes them), as --draft-costs does with this machin... |
| `STRATA_SPEC_FIXED_TABLE` | float | `—` | opt-in | cuda-hip | — | with STRATA_SPEC_FIXED=1: the round ms of windows of 1, 2, ... rows, comma separated, for every context bucket (unset: fixed where the co... |
| `STRATA_SPEC_GUMBEL` | flag | `—` | opt-in | cuda-hip | DETAILS.md:673, DETAILS.md:1846, README.md:92 | [reviewed] "Opt-in sampled drafting ... Gumbel-max coupled drafts (=1, +5.7 to +9%)". [release-v0.1.40.2.md:24] |
| `STRATA_SPEC_MIN_TEMP` | float | `0.0` | opt-in | cuda-hip | DETAILS.md:674 | [auto] documented for users (docs/DETAILS.md:575) |
| `STRATA_SPEC_PROB` | flag | `—` | opt-in | cuda-hip | DETAILS.md:673, DETAILS.md:691, DETAILS.md:702 | [reviewed] Opt-in probabilistic draft acceptance, documented. [release-v0.1.40.2.md:24] |
| `STRATA_SPEC_PROB_DT` | float | `1.0` | default | cuda-hip | — | [auto] tunable with a built-in default 1.0 (include/strata/core/spec_prob.hpp:57) |
| `STRATA_SPEC_PROB_GATE` | flag | `—` | opt-in | cuda-hip | DETAILS.md:696 | [auto] documented for users (docs/DETAILS.md:597) |
| `STRATA_SPEC_WATCH` | int | `—` | opt-in | cuda-hip | release-notes-0.2.2.md:47 | [auto] documented for users (docs/release-notes-0.2.2.md:47) |
| `STRATA_SPILL_OFF` | flag | `—` | default | cuda-hip | MULTI_GPU.md:233 | [auto] on unless set to 0 (src/program/generate.cpp:4077) |
| `STRATA_SPIN_MAX` | int | `0` | opt-in | sycl | — | SYCL header environment switch scanned from engine/sycl/include. |
| `STRATA_SPLIT_CHUNK16K` | int | `—` | rollback | cuda-hip | MULTI_GPU.md:153 | [reviewed] Layer split went back to 8192; SPLIT_CHUNK16K=1 keeps 16K (0.1.44/0.2.11). [round0212/PLAN.md:124] |
| `STRATA_SPLIT_COMMIT_ASYNC` | flag | `—` | opt-in | cuda-hip | — | #3819, opt-in (off by default): a layer split commits without the host wait, as one GPU does; not with --batch; STRATA_COMMIT_SYNC=1 stil... |
| `STRATA_SPLIT_CPU_SHARE` | flag | `—` | default | cuda-hip | — | a layer split of exactly two CUDA cards arms the CPU prefill share by default, as one card does; =0 turns it off and the split streams ev... |
| `STRATA_SPLIT_DFLASH2` | int | `—` | opt-in | cuda-hip | — | [int-oneeng-fix] architecture-branch switch (0.2.30 arch): off by default (split DFlash2 stage taps) |
| `STRATA_SPLIT_FEWER_PCT` | float | `—` | rollback | cuda-hip | MULTI_GPU.md:252 | Threshold in percent for the FEWER CARDS line of the auto layer split (default 20). 0 disables the line (#6758). |
| `STRATA_SPLIT_HEADROOM` | int | `—` | opt-in | sycl | INTEL_ARC.md:135 | [auto] documented for users (docs/INTEL_ARC.md:137) |
| `STRATA_SPLIT_HEADROOM_TOL` | float | `—` | opt-in | sycl | INTEL_ARC.md:135 | [auto] documented for users (docs/INTEL_ARC.md:137) |
| `STRATA_SPLIT_LEND_RESERVE` | flag | `—` | rollback | cuda-hip | DETAILS.md:288 | #7089 (PR #7091 by @svonolfen): how much of the layer split's prompt-path lend regions the RAM budget reserves before it fills the expert... |
| `STRATA_SPLIT_LINK_MIN` | string | `—` | opt-in | cuda-hip | MULTI_GPU.md:154 | gap from which a slow link scales the auto split's miss cost (default 4; =3 puts fewer layers on a x2 card beside a x8 one: 4K prompt 5,9... |
| `STRATA_SPLIT_MTP_BATCH` | string | `—` | opt-in | cuda-hip | BATCHING.md:313, MULTI_GPU.md:149, MULTI_GPU.md:296 | [reviewed] "prompt 32K +7.5% (10 of 10), decode flat"; shipped as opt-in. [release-v0.1.42.md:73] |
| `STRATA_SPLIT_OVERLAP` | int | `—` | opt-in | cuda-hip | LOOPED_ADAPTER.md:115, MULTI_GPU.md:155, MULTI_GPU.md:174 | [reviewed] PORT-OPTIN candidate, documented layer-split overlap, off by default. [notes-145-pp-batch.md:26] |
| `STRATA_SPLIT_OWN` | flag | `—` | rollback | cuda-hip, sycl | MULTI_GPU.md:147, MULTI_GPU.md:293, README.md:87 | [reviewed] Split keeps 0.1.29 own buffers by default; =1 selects the slower shared buffers. [src comment (generate.cpp split buffers)] |
| `STRATA_SPLIT_OWN_BUFFERS` | flag | `—` | default | cuda-hip, sycl | — | [auto] on unless set to 0 (src/program/generate.cpp:10347) |
| `STRATA_SPLIT_UNIFORM` | flag | `—` | opt-in | cuda-hip | MULTI_GPU.md:137 | [reviewed] "#2418 DONE (opt-in): STRATA_SPLIT_UNIFORM=1 cherry-picked ... documented". [notes-145-fix3.md:49] |
| `STRATA_SPLIT_WAIT_MS` | int | `30000` | opt-in | cuda-hip | MULTI_GPU.md:177 | [auto] documented for users (docs/MULTI_GPU.md:171) |
| `STRATA_SSD_GBPS` | float | `—` | opt-in | cuda-hip | DETAILS.md:360 | [auto] documented for users (docs/DETAILS.md:308) |
| `STRATA_SSD_KEEPALIVE_WINDOW` | float | `100.0` | default | cuda-hip, sycl | — | [auto] tunable with a built-in default 100.0 (src/program/generate.cpp:5362) |
| `STRATA_STACK_ISOLATE` | flag | `—` | default | hip | AMD_HIP.md:161 | [auto] on unless set to 0 (src/program/generate.cpp:21479) |
| `STRATA_STAGER_BATCH` | int | `1` | default | cuda-hip | — | [reviewed] Stager batch-size tuning knob. [src/prefill/prefill.cpp:706] |
| `STRATA_STAGER_SLEEP` | flag | `—` | opt-in | cuda-hip, sycl | DETAILS.md:1268, DETAILS.md:1848, README.md:341 | [reviewed] Documented: much less CPU, 5-6% slower prompt reads. [docs/DETAILS.md:1539] |
| `STRATA_STAGER_SSD` | flag | `—` | opt-in | cuda-hip | DETAILS.md:1266 | [reviewed] Documented: =1/0 forces stager profile. [docs/DETAILS.md:1061] |
| `STRATA_STAGE_PIN` | int | `0` | opt-in | cuda-hip | DETAILS.md:1316, DETAILS.md:1840 | [reviewed] "STRATA_STAGE_PIN=1, opt-in since 0.1.41". [notes-145-pp-cache.md:31] |
| `STRATA_STATE_HASH` | flag | `—` | opt-in | cuda-hip, sycl | SPLIT_SERVE.md:123 | [auto] documented for users (docs/SPLIT_SERVE.md:123) |
| `STRATA_SUFFIX_CONS` | int | `—` | opt-in | cuda-hip | — | Consensus lookup of the suffix drafter (Q4-C1): with 2 or more earlier occurrences of the current suffix only the continuation they agree... |
| `STRATA_SUFFIX_DIGIT0` | int | `—` | opt-in | cuda-hip | — | Numeric progression drafter of the suffix drafter (Q4-C1): the token id of '0' ('0'..'9' consecutive ids, 15 for the Qwen4 tokenizer). Co... |
| `STRATA_SUFFIX_SHADOW` | flag | `—` | opt-in | cuda-hip | DETAILS.md:1632 | JSON-escaped and unified-diff shadow proposers of the suffix drafter (needs the pack's tokenizer): 1 on, 0 off. Unset: off (0.1.75.1) unl... |
| `STRATA_SUFFIX_V2` | flag | `—` | opt-in | cuda-hip | DETAILS.md:1631 | The suffix (prompt lookup) drafter's index: 1 = the #8211 index (8 ways, a 6-gram table, a cursor hint; about 3x the index memory), 0 = t... |
| `STRATA_SUFFIX_V3` | flag | `—` | opt-in | cuda-hip | — | Opt-in Stage 3A speculative-editing generalization of SuffixDrafter/ShadowSam (#8707): forward-cursor proximity re-lock (+16 bonus in [cu... |
| `STRATA_SWITCH_POINT` | flag | `—` | rollback | cuda-hip | DETAILS.md:1250 | Default: on for one class of card, off for every other (CUDA builds only; HIP never): NVIDIA discrete on PCIe, one GPU, link probe ran, c... |
| `STRATA_SYCL_A770_FAST` | flag | `—` | opt-in | sycl | — | SYCL header environment switch scanned from engine/sycl/include. |
| `STRATA_SYCL_BF16_DET` | string | `—` | rollback | sycl | — | Intel Arc: the prompt path's bf16 GEMMs with 64 or fewer outputs (ssm alpha/beta, hyper-connection inject) run on a fixed-order kernel be... |
| `STRATA_SYCL_BMG_EXPERT_WINDOW` | flag | `—` | opt-in | sycl | INTEL.md:508 | PR #6567: Battlemage grouped routed-expert prefill window width |
| `STRATA_SYCL_BMG_ROUTED_EXPERTS` | flag | `—` | rollback | sycl | INTEL.md:507 | PR #6567: Battlemage grouped routed-expert prefill path (auto/on/off) |
| `STRATA_SYCL_DENSE_Q8` | flag | `—` | rollback | sycl | — | On by default (#4741): a BF16/F16 dense projection of a GGUF (GSQ-RCO attn_{k,v}, UD-Q8_K_XL trunk) is served as Q8_0 at load; STRATA_SYC... |
| `STRATA_SYCL_EXPERT_VMM` | flag | `—` | opt-in | sycl | — | Fixed-range Level Zero expert cache on Windows UMA (#9429) |
| `STRATA_SYCL_GDN_PREFILL_REG_QK` | flag | `—` | rollback | sycl | INTEL.md:530 | Opt-in (=1), off by default: register-resident QK variant of the GDN prompt kernel (sycl/src/prefill/kernels.dp.cpp:2762). Read from the ... |
| `STRATA_SYCL_GEMM_STAGE` | flag | `—` | opt-in | sycl | INTEL.md:221, INTEL.md:546 | [reviewed] Documented, off on Battlemage; =1 forces staging (hardware workaround). [docs/INTEL.md:402] |
| `STRATA_SYCL_IQ2_XXS_I8` | flag | `—` | opt-in | sycl | INTEL.md:703, INTEL_INT8_EXPERTS.md:32 | SYCL header environment switch scanned from engine/sycl/include. |
| `STRATA_SYCL_IQ4_LOOKUP` | int | `—` | rollback | sycl | — | ON by default; =0 turns it off: the IQ4 matrix-vector kernel selects its table values by bit select, not a lookup, unless set to 0 (use_b... |
| `STRATA_SYCL_IQ4_PAIR_REUSE` | flag | `—` | rollback | sycl | — | ON by default; =0 turns it off: pair reuse in the IQ4 matrix-vector kernel (sycl/src/kernels/cuda/native_mmvq.dp.cpp:3737). Read from the... |
| `STRATA_SYCL_IQ4_Q8_SPLIT` | flag | `—` | rollback | sycl | — | ON by default; =0 turns it off: split Q8 activation handling in the IQ4 matrix-vector kernel (sycl/src/kernels/cuda/native_mmvq.dp.cpp:37... |
| `STRATA_SYCL_NO_GRAPH` | flag | `—` | opt-in | sycl | INTEL.md:721 | Opt-in (=1), off by default: run SYCL decode verify windows eagerly on the queue without command_graph capture/replay (engine/sycl/src/co... |
| `STRATA_SYCL_NO_XMX` | flag | `—` | opt-in | sycl | INTEL.md:387, INTEL.md:528 | [reviewed] Inkling 2 Mini SYCL engine: 1 turns the oneMKL XMX GEMM path off (INK_SYCL_NO_XMX=1 is the older name). On Arc A-series (Alche... |
| `STRATA_SYCL_Q2_WORD_EXPAND` | flag | `—` | rollback | sycl | — | ON by default; =0 turns it off: the Q2 word-expand path of the IQ kernels is taken unless the variable starts with 0 (q2_word_expand_enab... |
| `STRATA_SYCL_QSA_CHUNK_DOWN` | flag | `—` | rollback | sycl | INTEL.md:47 | ON by default; =0 turns it off: chunked down projection of the QSA decode attention (sycl/src/kernels/cuda/qsa_decode_attn.dp.cpp:963). R... |
| `STRATA_SYCL_QSA_VALUE8_K8_VEC` | flag | `—` | rollback | sycl | — | ON by default; =0 turns it off: the vector variant of the QSA value kernel with 8 keys (sycl/src/kernels/cuda/qsa_decode_attn.dp.cpp:2569... |
| `STRATA_SYCL_QWEN4_DEVICE_EXPERTS` | flag | `—` | default | sycl | INTEL.md:26 | SYCL Qwen4 BMG device-side Q4S expert grouping (#9661) |
| `STRATA_SYCL_QWEN4_GDN_C16` | flag | `—` | opt-in | sycl | INTEL.md:13 | Use the fused GDN prefill mixer for native Qwen4 Q4S tiers in Battlemage AOT builds with =1. This can change the output. |
| `STRATA_SYCL_QWEN4_PROMPT_XMX` | flag | `—` | rollback | sycl | INTEL.md:50 | Set to 0 to restore the previous Qwen4 GGUF prompt paths for the hyper-connection mix, Q4_K expert down projection and DFlash 2 context p... |
| `STRATA_SYCL_TLA_ATTN` | flag | `—` | opt-in | sycl | INTEL.md:700 | Opt-in (=1), off by default: Battlemage FP32 TLA sparse prompt attention for INT8 KV (cap=2051) when built with third_party/sycl-tla (eng... |
| `STRATA_SYCL_VMM` | flag | `—` | rollback | sycl | — | Enable or disable (0) the Level Zero virtual-memory reservation and physical-slab mapping allocator on Intel Arc GPUs. |
| `STRATA_SY_L0_V2` | flag | `—` | rollback | sycl | — | Intel Arc (SYCL), Windows: the engine sets SYCL_UR_USE_LEVEL_ZERO_V2=1 (the Level Zero v2 adapter, which removes the per-launch submissio... |
| `STRATA_TEST_BELL_SLEEP_US` | int | `0` | opt-in | cuda-hip | BATCHING.md:342 | [auto] documented for users (docs/BATCHING.md:280) |
| `STRATA_TG_FLUSH_US` | int | `2000` | default | cuda-hip, sycl | — | [auto] tunable with a built-in default 2000 (src/core/session.cpp:935) |
| `STRATA_TINY_CACHE` | flag | `—` | opt-in | cuda-hip | DETAILS.md:147 | [reviewed] Track 6A tiny-cache rules (adaptive swaps 96 -> 16 and the top quarter of the profile pinned below 15% of the experts in VRAM)... |
| `STRATA_TOPK_512` | string | `—` | opt-in | cuda-hip | DETAILS.md:1629 | 512-thread register top-k for prompt active_blocks <= 4096 (claimed bit-exact; M1 race fixed): 1 on, 0 off. Unset: off (0.1.75.1) unless ... |
| `STRATA_TOPK_MULTI` | flag | `0` | opt-in | cuda-hip | OLDER_GPUS.md:189 | [auto] documented for users (docs/OLDER_GPUS.md:188) |
| `STRATA_TOPK_OLD` | flag | `—` | opt-in | cuda, cuda-hip, sycl | AMD_HIP.md:340, DETAILS.md:1434, INTEL.md:46 | [auto] documented for users (docs/AMD_HIP.md:313) |
| `STRATA_TOPK_REG_MIN_BLOCKS` | int | `-1` | default | cuda-hip | STRIX_HALO.md:114 | [auto] on by default for some GPU architectures only (gfx1151 src/core/arch_defaults.cpp:76=4096); opt-in elsewhere; the variable overrid... |
| `STRATA_TOPK_SAMPLE` | int | `-1` | rollback | cuda-hip | DETAILS.md:1418, DETAILS.md:1580, NVIDIA_V100.md:57 | [auto] described as on by default (code); rollback wording at code; name first appears in v0.1.45 |
| `STRATA_TOPK_SPLIT` | string | `-1` | rollback | cuda, cuda-hip | DETAILS.md:1418, DETAILS.md:1434 | [auto] described as on by default (code); rollback wording at code; name first appears in v0.1.45 |
| `STRATA_TOPK_SPLIT_AT` | flag | `—` | opt-in | cuda | DETAILS.md:1426 | Opt-in positive cell-count threshold for splitting QSA top-k. |
| `STRATA_TOPK_STREAM` | flag | `—` | rollback | cuda-hip, sycl | AMD_HIP.md:340, DETAILS.md:1338, TROUBLESHOOTING.md:268 | [auto] on unless set to 0 (src/kernels/cuda/qsa_select.cu:2979); rollback wording at docs/TROUBLESHOOTING.md:253; name first appears in v... |
| `STRATA_TOPK_WIDE_V2` | int | `—` | opt-in | cuda-hip | DETAILS.md:1630 | Minimum active_blocks for the 2-pass radix QSA top-k (claimed bit-exact; 0 = off, 1 = 4096). Unset: off (0.1.75.1) unless the #8211 parts... |
| `STRATA_TQ_ISA` | flag | `—` | opt-in | cpu | GYRO.md:265 | [auto] documented for users (docs/GYRO.md:275) |
| `STRATA_TQ_STAGE` | flag | `—` | rollback | cuda-hip | GYRO.md:96, GYRO.md:301, release-notes-0.2.2.md:37 | [reviewed] Staged codebook on by default for cc 6.0; =0 turns off, =1 forces elsewhere. [phaseA-tests/notes-022-pascaltq.md:65] |
| `STRATA_TSUM` | flag | `-1` | default | cuda-hip, sycl | DETAILS.md:1580, NVIDIA_V100.md:57, NVIDIA_V100.md:80 | [auto] on by default for some GPU architectures only (gfx12 src/core/arch_defaults.cpp:53=1; gfx1151 src/core/arch_defaults.cpp:83=1); op... |
| `STRATA_UBTREE` | int | `0` | default | cuda, cuda-hip | — | Default 1 on desktop sm_120 (opt-in elsewhere; 0 disables): zero-retrain T<=8 UBTree DFlash2 selector + 0-ULP DFS GDN tree verify with pi... |
| `STRATA_UC_SWZ` | flag | `—` | default | cuda-hip | — | Default-on on Ampere sm_86 via nv_defaults: swizzled prefill kernel path. |
| `STRATA_UMA` | flag | `—` | rollback | sycl | INTEL.md:524, INTEL_ARC.md:196 | PR #6453: Intel Xe3 integrated GPU unified memory pool mode (auto/on/off) |
| `STRATA_UMA_COHERENT` | int | `—` | opt-in | hip | — | UMA coherent memory guard override in engine/include/strata/hip_uma_guard.hpp:262 |
| `STRATA_UMA_HEADROOM_GIB` | int | `—` | opt-in | cuda-hip, sycl | INTEL.md:525, INTEL_ARC.md:188, STRIX_HALO.md:31 | [auto] documented for users (docs/STRIX_HALO.md:102) |
| `STRATA_UMA_LATE_MIB` | int | `2560` | rollback | cuda-hip | STRIX_HALO.md:172 | [reviewed] RAM an integrated GPU's auto expert cache leaves for what the load allocates after it (#8724); 0 = only kLateAllocMib. [docs/S... |
| `STRATA_UMA_PIN_CAP` | flag | `—` | rollback | hip | BATCHING.md:178 | STRATA_UMA_PIN_CAP=0 keeps the RAM budget as given: on a Strix Halo (Windows HIP) with --batch 2 or more the engine cuts the pinned RAM c... |
| `STRATA_UMA_PREFILL_BORROW` | flag | `—` | rollback | sycl | INTEL.md:723, INTEL_ARC.md:188 | Off by default on integrated Intel Arc UMA GPUs (#4712, docs/INTEL_ARC.md): keeps prefill on exact owned buffers instead of borrowing exp... |
| `STRATA_UMA_RESERVE_GIB` | flag | `—` | rollback | cuda-hip | release-notes-0.2.2.md:16, STRIX_HALO.md:169 | [reviewed] Reserve for Strix Halo UMA; "0 = the old sizing", shipped 0.2.2. [docs/release-notes-0.2.2.md:16] |
| `STRATA_UNBUFFERED_LOAD` | flag | `—` | opt-in | cuda-hip, sycl | QUANTS.md:139, TROUBLESHOOTING.md:284, README.md:9 | [reviewed] User option referenced in issue #1682; =1 forces unbuffered load. [notes-142b-cuda-triage.md:18] |
| `STRATA_UNIEP_COMM_COMP` | flag | `—` | opt-in | cuda-hip | — | [int-oneeng-fix] architecture-branch switch (0.2.30 arch): off by default (UniEP compressed communication) |
| `STRATA_UNIEP_MULTICAST` | flag | `—` | opt-in | cuda-hip | — | [int-oneeng-fix] architecture-branch switch (0.2.30 arch): off by default (UniEP multicast; the old notes call the group STRATA_UNIEP) |
| `STRATA_UNIEP_MULTICAST_EXACT` | flag | `—` | opt-in | cuda-hip | — | [int-oneeng-fix] architecture-branch switch (0.2.30 arch): off by default (exact form of STRATA_UNIEP_MULTICAST) |
| `STRATA_USM_HOST_CAP_MIB` | int | `—` | opt-in | sycl | — | Override the total pinned USM host expert mirror budget in MiB on Intel Arc GPUs. |
| `STRATA_USM_HOST_CHUNK_MIB` | int | `—` | opt-in | sycl | — | Override the per-slab USM host allocation size in MiB (default 128 MiB on Arc A-series Alchemist, 512 MiB on Battlemage). |
| `STRATA_VERIFY_ALL_SLOTS` | flag | `—` | opt-in | sycl | INTEL.md:226 | [auto] documented for users (docs/INTEL.md:158) |
| `STRATA_VERIFY_ASYNC_LAUNCH` | flag | `—` | default | cuda-hip | AMD_HIP.md:185, AMD_HIP.md:188, DETAILS.md:1261 | [auto] on by default for some GPU architectures only (gfx1151 (Windows) src/core/arch_defaults.cpp:227=1); opt-in elsewhere; the variable... |
| `STRATA_VERIFY_DEVICE_HITS` | int | `—` | default | cuda, cuda-hip | — | enabled by default on sm_86, gfx12, sm_121 via engine/src/core/nv_defaults.cpp:74,103,135,217 (read in verify.cpp:1419,1426) |
| `STRATA_VERIFY_DEVICE_PLAN` | string | `—` | default | cuda-hip, sycl | INTEL.md:106, INTEL.md:163, INTEL.md:172 | [reviewed] strata-sycl.sh sets it =1 for Intel users; launch-script set. [docs/INTEL.md:45] |
| `STRATA_VERIFY_EARLY_PLE_FLAG` | int | `—` | opt-in | cuda-hip | release-notes-0.2.2.md:47 | [auto] documented for users (docs/release-notes-0.2.2.md:47) |
| `STRATA_VERIFY_LEAN` | flag | `—` | default | sycl | INTEL.md:537 | [auto] on unless set to 0 (sycl/src/core/verify.cpp:843) |
| `STRATA_VERIFY_NO_HOST` | flag | `—` | opt-in | sycl | A770_SPEED_SPEC.md:417, A770_SPEED_SPEC.md:548, INTEL.md:106 | [reviewed] SYCL setting with several release-note fixes; user-visible. [release-v0.1.43.1.md:28] |
| `STRATA_VERIFY_PIPE` | flag | `—` | default | sycl | — | [auto] on unless set to 0 (sycl/src/core/verify.cpp:2236) |
| `STRATA_VERIFY_SPLIT` | flag | `—` | default | sycl | — | [auto] on unless set to 0 (sycl/src/core/verify.cpp:1833) |
| `STRATA_VERIFY_TIMEOUT_S` | int | `—` | opt-in | cuda-hip | — | Per-layer verify-window wait timeout in seconds (default 20 s on CUDA, 30 s on HIP; #5718) before one-shot flag re-publish and 5 s grace. |
| `STRATA_VERIFY_W8A8` | int | `—` | opt-in | cuda-hip | — | Opt-in (=1) W8A8 dense verify projection kernel on CUDA. |
| `STRATA_VHEAD_BITPLANE` | flag | `0` | opt-in | cuda-hip | — | opt-in bitplane value-head kernel in engine/src/kernels/cuda/vhead_bitplane.cu:674 |
| `STRATA_VOLTA_FOREVER` | string | `—` | opt-in | cuda-hip | — | override volta-forever shim detection on sm_70 (1 forces LAZY loading and 512-thread graph cap, 0 disables) |
| `STRATA_VRAM_FREE` | flag | `—` | opt-in | cuda-hip | DETAILS.md:1850, release-notes-0.2.7.md:53 | [auto] documented for users (docs/DETAILS.md:1541), 1 more |
| `STRATA_WARM_GRAPHS` | flag | `—` | default | sycl | BUILD.md:92, README.md:65, BUILD.md:90 | [auto] on unless set to 0 (sycl/src/program/generate.cpp:13304) |
| `STRATA_WATCHDOG_IO_S` | flag | `—` | default | cuda-hip | — | [reviewed] Tunes hung-engine watchdog (on by default). [release-v0.1.41.md:40] |
| `STRATA_WATCHDOG_S` | string | `60` | opt-in | cuda-hip, sycl | DETAILS.md:1665 | [reviewed] User-tunable stall watchdog seconds. [phaseA-tests/triage-1015-pm.md:123] |
| `STRATA_WDDM_BUDGET` | int | `—` | opt-in | hip, sycl | AMD_HIP.md:152 | [auto] documented for users (docs/AMD_HIP.md:152) |
| `STRATA_WDDM_SHARED_RESERVE_MIB` | int | `2048` | rollback | cuda-hip | — | Windows: the WDDM shared-segment cut of the resident complement (two or more CUDA devices) keeps this many MiB (default 2048) (RESULTS-02... |
| `STRATA_WDDM_VRAM_FLOOR` | flag | `—` | default | cuda-hip | — | Windows WDDM discrete GPUs: enforces tiered free-VRAM safety floor (1280/960/640/448 MiB) after all late allocations so driver 595+/621.0... |
| `STRATA_WINDOW_SYNC` | int | `0` | default | sycl | — | [reviewed] "default is 1 on an i915 card, 0 elsewhere"; arch default, 0/2 tune. [code comment (sycl)] |
| `STRATA_WIN_L0_DIRECT_COPY` | flag | `—` | rollback | sycl | INTEL.md:719 | On by default on Windows SYCL (#6162, docs/INTEL.md): routes large host-to-device DMA through a direct Level Zero immediate copy command ... |
| `STRATA_XMXG_SMALL_BELOW` | int | `96` | opt-in | sycl | — | SYCL Xe2 grouped-XMX small-tile threshold (#9428) |
| `STRATA_XN_F16` | flag | `—` | rollback | cuda-hip | DETAILS.md:1422 | [auto] on unless set to 0 (src/prefill/prefill.cpp:2011); rollback wording at code; name first appears in v0.1.45 |
| `STRATA_XTX_Q4` | flag | `—` | opt-in | cuda-hip | AMD_HIP.md:726, AMD_HIP.md:728 | HIP RX 7900 XTX only opt-in Q4 path (ignored on non-HIP builds). |
| `STRATA_ZERO_COPY_COMBINE` | int | `—` | opt-in | cuda-hip | — | Added via consolidated community Qwen4 PR stack. |
