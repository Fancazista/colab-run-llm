# Complete `llama.cpp` CLI Flags & Environment Variables

Auto-extracted directly from `common/arg.cpp` (commit `5c28615b8266246ce5859320fad5ca622682e4aa`).
Total option definitions: **368**.

| Flags | Value | Env Var | Applies To | Description |
|---|---|---|---|---|
| `-h`, `--help`, `--usage` | *(bool)* | — | COMMON, DOWNLOAD | print usage and exit |
| `--version` | *(bool)* | — | ALL | show version and build info |
| `-cl`, `--cache-list` | *(bool)* | — | ALL | show list of models in cache |
| `--completion-bash` | *(bool)* | — | ALL | print source-able bash completion script for llama.cpp |
| `--server-base` | `URL` | — | CLI | connect to this server instead of starting a new one, example: 'http://localhost:9931' (default: none) |
| `--verbose-prompt` | *(bool)* | — | COMPLETION, CLI, EMBEDDING, RETRIEVAL | print a verbose prompt before generation (default: %s)truefalse |
| `--display-prompt` | *(bool)* | — | COMPLETION, CLI | --no-display-prompt |
| `-co`, `--color` | `[on|off|auto]` | — | COMPLETION, CLI, SPECULATIVE, LOOKUP | Colorize output to distinguish prompt and user input from generations ('on', 'off', or 'auto', default: 'auto') 'auto' enables colors when output is to a terminal |
| `-t`, `--threads` | `N` | `LLAMA_ARG_THREADS` | ALL | number of CPU threads to use during generation (default: %d) |
| `-tb`, `--threads-batch` | `N` | — | ALL | number of threads to use during batch and prompt processing (default: same as --threads) |
| `-C`, `--cpu-mask` | `M` | — | ALL | CPU affinity mask: arbitrarily long hex. Complements cpu-range (default: "") |
| `-Cr`, `--cpu-range` | `lo-hi` | — | ALL | range of CPUs for affinity. Complements --cpu-mask |
| `--cpu-strict` | `<0|1>` | — | ALL | use strict CPU placement (default: %u) |
| `--prio` | `N` | — | ALL | set process/thread priority : low(-1), normal(0), medium(1), high(2), realtime(3) (default: %d) |
| `--poll` | `<0...100>` | — | ALL | use polling level to wait for work (0 - no polling, default: %u) |
| `-Cb`, `--cpu-mask-batch` | `M` | — | ALL | CPU affinity mask: arbitrarily long hex. Complements cpu-range-batch (default: same as --cpu-mask) |
| `-Crb`, `--cpu-range-batch` | `lo-hi` | — | ALL | ranges of CPUs for affinity. Complements --cpu-mask-batch |
| `--cpu-strict-batch` | `<0|1>` | — | ALL | use strict CPU placement (default: same as --cpu-strict) |
| `--prio-batch` | `N` | — | ALL | set process/thread priority : 0-normal, 1-medium, 2-high, 3-realtime (default: %d) |
| `--poll-batch` | `<0|1>` | — | ALL | use polling to wait for work (default: same as --poll) |
| `-lcs`, `--lookup-cache-static` | `FNAME` | — | LOOKUP, SERVER | path to static lookup cache to use for lookup decoding (not updated by generation) |
| `-lcd`, `--lookup-cache-dynamic` | `FNAME` | — | LOOKUP, SERVER | path to dynamic lookup cache to use for lookup decoding (updated by generation) |
| `-c`, `--ctx-size` | `N` | `LLAMA_ARG_CTX_SIZE` | ALL | size of the prompt context (default: %d, 0 = loaded from model) |
| `--kv-unified-per-slot` | `N` | `LLAMA_ARG_KV_UNIFIED_PER_SLOT` | SERVER | context limit per parallel slot (default: unset, behavior unchanged). when set without -c/--ctx-size, the shared KV pool is sized to n_parallel*N |
| `-n`, `--predict`, `--n-predict` | `N` | `LLAMA_ARG_N_PREDICT` | ALL | number of tokens to predict (default: %d, -1 = infinity, -2 = until context filled)number of tokens to predict (default: %d, -1 = infinity) |
| `-b`, `--batch-size` | `N` | `LLAMA_ARG_BATCH` | ALL | logical maximum batch size (default: %d) |
| `-ub`, `--ubatch-size` | `N` | `LLAMA_ARG_UBATCH` | ALL | physical maximum batch size (default: %d) |
| `--keep` | `N` | — | ALL | number of tokens to keep from the initial prompt (default: %d, -1 = all) |
| `--swa-full` | *(bool)* | `LLAMA_ARG_SWA_FULL` | ALL | use full-size SWA cache (default: %s) [(more info)](https://github.com/ggml-org/llama.cpp/pull/13194#issuecomment-2868343055)truefalse |
| `-ctxcp`, `--ctx-checkpoints`, `--swa-checkpoints` | `N` | `LLAMA_ARG_CTX_CHECKPOINTS` | SERVER, CLI | max number of context checkpoints to create per slot (default: %d)[(more info)](https://github.com/ggml-org/llama.cpp/pull/15293) |
| `-cms`, `--checkpoint-min-step` | `N` | `LLAMA_ARG_CHECKPOINT_MIN_SPACING_NT` | SERVER | minimum spacing between context checkpoints in tokens (default: %d, 0 = no minimum) |
| `-cram`, `--cache-ram` | `N` | `LLAMA_ARG_CACHE_RAM` | SERVER, CLI | set the maximum cache size in MiB (default: %d, 0 for decision models, -1 - no limit, 0 - disable)[(more info)](https://github.com/ggml-org/llama.cpp/pull/16391) |
| `-kvu`, `--kv-unified` | *(bool)* | `LLAMA_ARG_KV_UNIFIED` | SERVER, PERPLEXITY, BATCHED, BENCH, PARALLEL, SPECULATIVE | -no-kvu--no-kv-unified |
| `--cache-idle-slots` | *(bool)* | `LLAMA_ARG_CACHE_IDLE_SLOTS` | SERVER | --no-cache-idle-slots |
| `--context-shift` | *(bool)* | `LLAMA_ARG_CONTEXT_SHIFT` | COMPLETION, CLI, SERVER, IMATRIX, PERPLEXITY | --no-context-shift |
| `--chunks` | `N` | — | IMATRIX, PERPLEXITY, RETRIEVAL | max number of chunks to process (default: %d, -1 = all) |
| `-fa`, `--flash-attn` | `[on|off|auto]` | `LLAMA_ARG_FLASH_ATTN` | ALL | set Flash Attention use ('on', 'off', or 'auto', default: '%s') |
| `-p`, `--prompt` | `PROMPT` | — | ALL (excl: SERVER) | prompt to start generation with; for system message, use -sys |
| `-sys`, `--system-prompt` | `PROMPT` | — | COMPLETION, CLI, DIFFUSION, MTMD | system prompt to use with model (if applicable, depending on chat template) |
| `--perf` | *(bool)* | `LLAMA_ARG_PERF` | ALL | --no-perf |
| `--show-timings` | *(bool)* | `LLAMA_ARG_SHOW_TIMINGS` | CLI | --no-show-timings |
| `-f`, `--file` | `FNAME` | — | ALL (excl: SERVER) | a file containing the prompt (default: none) |
| `-sysf`, `--system-prompt-file` | `FNAME` | — | COMPLETION, CLI, DIFFUSION | a file containing the system prompt (default: none) |
| `--in-file` | `FNAME` | — | IMATRIX | an input file (use comma-separated values to specify multiple files) |
| `-bf`, `--binary-file` | `FNAME` | — | ALL (excl: SERVER) | binary file containing the prompt (default: none) |
| `-e`, `--escape` | *(bool)* | — | ALL | --no-escape |
| `-ptc`, `--print-token-count` | `N` | — | COMPLETION | print token count every N tokens (default: %d) |
| `--prompt-cache` | `FNAME` | — | COMPLETION | file to cache prompt state for faster startup (default: none) |
| `--prompt-cache-all` | *(bool)* | — | COMPLETION | if specified, saves user input and generations to cache as well |
| `--prompt-cache-ro` | *(bool)* | — | COMPLETION | if specified, uses the prompt cache but does not update it |
| `-r`, `--reverse-prompt` | `PROMPT` | — | COMPLETION, CLI, SERVER | halt generation at PROMPT, return control in interactive mode |
| `-sp`, `--special` | *(bool)* | — | COMPLETION, CLI, SERVER | special tokens output enabled (default: %s)truefalse |
| `-cnv`, `--conversation` | *(bool)* | — | COMPLETION | -no-cnv--no-conversation |
| `-st`, `--single-turn` | *(bool)* | — | COMPLETION, CLI | run conversation for a single turn only, then exit when done will not be interactive if first turn is predefined with --prompt (default: false) |
| `-i`, `--interactive` | *(bool)* | — | COMPLETION | run in interactive mode (default: %s)truefalse |
| `-if`, `--interactive-first` | *(bool)* | — | COMPLETION | run in interactive mode and wait for input right away (default: %s)truefalse |
| `-mli`, `--multiline-input` | *(bool)* | — | COMPLETION, CLI | allows you to write or paste multiple lines without ending each in '\\' |
| `--in-prefix-bos` | *(bool)* | — | COMPLETION | prefix BOS to user inputs, preceding the `--in-prefix` string |
| `--in-prefix` | `STRING` | — | COMPLETION | string to prefix user inputs with (default: empty) |
| `--in-suffix` | `STRING` | — | COMPLETION | string to suffix after user inputs with (default: empty) |
| `--warmup` | *(bool)* | — | COMPLETION, CLI, SERVER, MTMD, EMBEDDING, RETRIEVAL, PERPLEXITY, DEBUG | --no-warmup |
| `--spm-infill` | *(bool)* | — | SERVER | use Suffix/Prefix/Middle pattern for infill (instead of Prefix/Suffix/Middle) as some models prefer this. (default: %s)enableddisabled |
| `--samplers` | `SAMPLERS` | — | ALL | samplers that will be used for generation in the order, separated by \';\' (default: %s) |
| `-s`, `--seed` | `SEED` | — | ALL | RNG seed (default: %d, use random seed for %d) |
| `--sampler-seq`, `--sampling-seq` | `SEQUENCE` | — | ALL | simplified sequence for samplers that will be used (default: %s) |
| `--ignore-eos` | *(bool)* | — | ALL | ignore end of stream token and continue generating (implies --logit-bias EOS-inf) |
| `--temp`, `--temperature` | `N` | `LLAMA_ARG_TEMPERATURE` | ALL | temperature (default: %.2f) |
| `--top-k` | `N` | `LLAMA_ARG_TOP_K` | ALL | top-k sampling (default: %d, 0 = disabled) |
| `--top-p` | `N` | `LLAMA_ARG_TOP_P` | ALL | top-p sampling (default: %.2f, 1.0 = disabled) |
| `--min-p` | `N` | `LLAMA_ARG_MIN_P` | ALL | min-p sampling (default: %.2f, 0.0 = disabled) |
| `--top-nsigma`, `--top-n-sigma` | `N` | — | ALL | top-n-sigma sampling (default: %.2f, -1.0 = disabled) |
| `--xtc-probability` | `N` | — | ALL | xtc probability (default: %.2f, 0.0 = disabled) |
| `--xtc-threshold` | `N` | — | ALL | xtc threshold (default: %.2f, 1.0 = disabled) |
| `--typical`, `--typical-p` | `N` | — | ALL | locally typical sampling, parameter p (default: %.2f, 1.0 = disabled) |
| `--repeat-last-n` | `N` | — | ALL | last n tokens to consider for penalize (default: %d, 0 = disabled) |
| `--repeat-penalty` | `N` | `LLAMA_ARG_REPEAT_PENALTY` | ALL | penalize repeat sequence of tokens (default: %.2f, 1.0 = disabled) |
| `--presence-penalty` | `N` | `LLAMA_ARG_PRESENCE_PENALTY` | ALL | repeat alpha presence penalty (default: %.2f, 0.0 = disabled) |
| `--frequency-penalty` | `N` | `LLAMA_ARG_FREQUENCY_PENALTY` | ALL | repeat alpha frequency penalty (default: %.2f, 0.0 = disabled) |
| `--dry-multiplier` | `N` | — | ALL | set DRY sampling multiplier (default: %.2f, 0.0 = disabled) |
| `--dry-base` | `N` | — | ALL | set DRY sampling base value (default: %.2f) |
| `--dry-allowed-length` | `N` | — | ALL | set allowed length for DRY sampling (default: %d) |
| `--dry-penalty-last-n` | `N` | — | ALL | set DRY penalty for the last n tokens (default: %d, 0 = disable) |
| `--dry-sequence-breaker` | `STRING` | — | ALL | add sequence breaker for DRY sampling, clearing out default breakers (%s) in the process; use "none" to not use any sequence breakers none' \ ' \ , '' |
| `--adaptive-target` | `N` | — | ALL | adaptive-p: select tokens near this probability (valid range 0.0 to 1.0; negative = disabled) (default: %.2f) [(more info)](https://github.com/ggml-org/llama.cpp/pull/17927) |
| `--adaptive-decay` | `N` | — | ALL | adaptive-p: decay rate for target adaptation over time. lower values are more reactive, higher values are more stable. (valid range 0.0 to 0.99) (default: %.2f) |
| `--dynatemp-range` | `N` | — | ALL | dynamic temperature range (default: %.2f, 0.0 = disabled) |
| `--dynatemp-exp` | `N` | — | ALL | dynamic temperature exponent (default: %.2f) |
| `--mirostat` | `N` | — | ALL | use Mirostat sampling. Top K, Nucleus and Locally Typical samplers are ignored if used. (default: %d, 0 = disabled, 1 = Mirostat, 2 = Mirostat 2.0) |
| `--mirostat-lr` | `N` | — | ALL | Mirostat learning rate, parameter eta (default: %.2f) |
| `--mirostat-ent` | `N` | — | ALL | Mirostat target entropy, parameter tau (default: %.2f) |
| `-l`, `--logit-bias` | `TOKEN_ID(+/-)BIAS` | — | ALL | modifies the likelihood of token appearing in the completion, i.e. `--logit-bias 15043+1` to increase likelihood of token ' Hello', or `--logit-bias 15043-1` to decrease likelihood of token ' Hello' |
| `--grammar` | `GRAMMAR` | — | ALL | BNF-like grammar to constrain generations (see samples in grammars/ dir) |
| `--grammar-file` | `FNAME` | — | ALL | file to read grammar from |
| `-j`, `--json-schema` | `SCHEMA` | — | ALL | JSON schema to constrain generations (https://json-schema.org/), e.g. `{"type": "object"}` for any JSON object |
| `-jf`, `--json-schema-file` | `FILE` | — | ALL | File containing a JSON schema to constrain generations (https://json-schema.org/), e.g. `{"type": "object"}` for any JSON object |
| `-bs`, `--backend-sampling` | *(bool)* | `LLAMA_ARG_BACKEND_SAMPLING` | ALL | enable backend sampling (experimental) (default: disabled) |
| `--pooling` | `{none,mean,cls,last,rank}` | `LLAMA_ARG_POOLING` | EMBEDDING, RETRIEVAL, SERVER, DEBUG | pooling type for embeddings, use model default if unspecified |
| `--attention` | `{causal,non-causal}` | — | EMBEDDING | attention type for embeddings, use model default if unspecified |
| `--rope-scaling` | `{none,linear,yarn}` | `LLAMA_ARG_ROPE_SCALING_TYPE` | ALL | RoPE frequency scaling method, defaults to linear unless specified by the model |
| `--rope-scale` | `N` | `LLAMA_ARG_ROPE_SCALE` | ALL | RoPE context scaling factor, expands context by a factor of N |
| `--rope-freq-base` | `N` | `LLAMA_ARG_ROPE_FREQ_BASE` | ALL | RoPE base frequency, used by NTK-aware scaling (default: loaded from model) |
| `--rope-freq-scale` | `N` | `LLAMA_ARG_ROPE_FREQ_SCALE` | ALL | RoPE frequency scaling factor, expands context by a factor of 1/N |
| `--yarn-orig-ctx` | `N` | `LLAMA_ARG_YARN_ORIG_CTX` | ALL | YaRN: original context size of model (default: %d = model training context size) |
| `--yarn-ext-factor` | `N` | `LLAMA_ARG_YARN_EXT_FACTOR` | ALL | YaRN: extrapolation mix factor (default: %.2f, 0.0 = full interpolation) |
| `--yarn-attn-factor` | `N` | `LLAMA_ARG_YARN_ATTN_FACTOR` | ALL | YaRN: scale sqrt(t) or attention magnitude (default: %.2f) |
| `--yarn-beta-slow` | `N` | `LLAMA_ARG_YARN_BETA_SLOW` | ALL | YaRN: high correction dim or alpha (default: %.2f) |
| `--yarn-beta-fast` | `N` | `LLAMA_ARG_YARN_BETA_FAST` | ALL | YaRN: low correction dim or beta (default: %.2f) |
| `-gan`, `--grp-attn-n` | `N` | `LLAMA_ARG_GRP_ATTN_N` | COMPLETION, PASSKEY | group-attention factor (default: %d) |
| `-gaw`, `--grp-attn-w` | `N` | `LLAMA_ARG_GRP_ATTN_W` | COMPLETION | group-attention width (default: %d) |
| `-kvo`, `--kv-offload` | *(bool)* | `LLAMA_ARG_KV_OFFLOAD` | ALL | -nkvo--no-kv-offload |
| `--repack` | *(bool)* | `LLAMA_ARG_REPACK` | ALL | -nr--no-repack |
| `--no-host` | *(bool)* | `LLAMA_ARG_NO_HOST` | ALL | bypass host buffer allowing extra buffers to be used |
| `-ctk`, `--cache-type-k` | `TYPE` | `LLAMA_ARG_CACHE_TYPE_K` | ALL | KV cache data type for K allowed values: %s (default: %s) |
| `-ctv`, `--cache-type-v` | `TYPE` | `LLAMA_ARG_CACHE_TYPE_V` | ALL | KV cache data type for V allowed values: %s (default: %s) |
| `--hellaswag` | *(bool)* | — | PERPLEXITY | compute HellaSwag score over random tasks from datafile supplied with -f |
| `--hellaswag-tasks` | `N` | — | PERPLEXITY | number of tasks to use when computing the HellaSwag score (default: %zu) |
| `--winogrande` | *(bool)* | — | PERPLEXITY | compute Winogrande score over random tasks from datafile supplied with -f |
| `--winogrande-tasks` | `N` | — | PERPLEXITY | number of tasks to use when computing the Winogrande score (default: %zu) |
| `--multiple-choice` | *(bool)* | — | PERPLEXITY | compute multiple choice score over random tasks from datafile supplied with -f |
| `--multiple-choice-tasks` | `N` | — | PERPLEXITY | number of tasks to use when computing the multiple choice score (default: %zu) |
| `--kl-divergence` | *(bool)* | — | PERPLEXITY | computes KL-divergence to logits provided via --kl-divergence-base |
| `--save-all-logits`, `--kl-divergence-base` | `FNAME` | — | PERPLEXITY | set logits file |
| `--ppl-stride` | `N` | — | PERPLEXITY | stride for perplexity calculation (default: %d) |
| `--ppl-output-type` | `<0|1>` | — | PERPLEXITY | output type for perplexity calculation (default: %d) |
| `-np`, `--parallel` | `N` | `LLAMA_ARG_N_PARALLEL` | SERVER | number of server slots (default: %d, -1 = auto) |
| `-np`, `--parallel` | `N` | `LLAMA_ARG_N_PARALLEL` | ALL | number of parallel sequences to decode (default: %d) |
| `-ns`, `--sequences` | `N` | — | PARALLEL | number of sequences to decode (default: %d) |
| `-cb`, `--cont-batching` | *(bool)* | `LLAMA_ARG_CONT_BATCHING` | SERVER | -nocb--no-cont-batching |
| `-mm`, `--mmproj` | `FILE` | `LLAMA_ARG_MMPROJ` | ALL | path to a multimodal projector file. see tools/mtmd/README.md note: if -hf is used, this argument can be omitted |
| `-mmu`, `--mmproj-url` | `URL` | `LLAMA_ARG_MMPROJ_URL` | ALL | URL to a multimodal projector file. see tools/mtmd/README.md |
| `--mmproj-auto` | *(bool)* | `LLAMA_ARG_MMPROJ_AUTO` | MTMD, SERVER, CLI, DOWNLOAD | --no-mmproj--no-mmproj-auto |
| `--mmproj-offload` | *(bool)* | `LLAMA_ARG_MMPROJ_OFFLOAD` | ALL | --no-mmproj-offload |
| `--image`, `--audio`, `--video` | `FILE` | — | MTMD, CLI | path to an image, audio, or video file. use with multimodal models, use comma-separated values for multiple files |
| `--image-min-tokens` | `N` | `LLAMA_ARG_IMAGE_MIN_TOKENS` | ALL | minimum number of tokens each image can take, only used by vision models with dynamic resolution (default: read from model) |
| `--image-max-tokens` | `N` | `LLAMA_ARG_IMAGE_MAX_TOKENS` | ALL | maximum number of tokens each image can take, only used by vision models with dynamic resolution (default: read from model) |
| `--mtmd-batch-max-tokens` | `N` | `LLAMA_ARG_MTMD_BATCH_MAX_TOKENS` | SERVER | maximum number of image tokens per batch when encoding images (default: %d) |
| `--video-fps` | `N` | `LLAMA_ARG_VIDEO_FPS` | ALL | target video frame rate (default: %.1f) |
| `--video-timestamp-interval` | `N` | `LLAMA_ARG_VIDEO_TIMESTAMP_INTERVAL` | ALL | interval in milliseconds between text timestamps (default: %) |
| `--video-ffmpeg-dir` | `DIR` | `LLAMA_ARG_VIDEO_FFMPEG_DIR` | ALL | path to the directory containing ffmpeg and ffprobe (default: search in PATH) |
| `--rpc` | `SERVERS` | `LLAMA_ARG_RPC` | ALL | comma-separated list of RPC servers (host:port) |
| `-lm`, `--load-mode` | `MODE` | `LLAMA_ARG_LOAD_MODE` | ALL | model loading mode (default: auto) - auto: mmap, unless a device does not support it - none: no special loading mode - mmap: memory-map model (if mmap disabled, slower load but may reduce pageouts if not using mlock) - mlock: force system to keep model in RAM rather than swapping or compressing - mmap+mlock: mmap + force system to keep model in RAM rather than swapping or compressing - dio: use DirectIO if available |
| `-lzm`, `--lazy-mode` | `MODE` | `LLAMA_ARG_LAZY_MODE` | ALL | on-demand reading of certain tensors, for example per-layer embeddings (default: auto) - on: read the rows of such tensors from disk on demand instead of keeping them resident (requires mmap) - auto: on, but only for tensors larger than 4 GiB - off: always keep them resident |
| `--numa` | `TYPE` | `LLAMA_ARG_NUMA` | ALL | attempt optimizations that help on some NUMA systems - distribute: spread execution evenly over all nodes - isolate: only spawn threads on CPUs on the node that execution started on - numactl: use the CPU map provided by numactl if run without this previously, it is recommended to drop the system page cache before using this see https://github.com/ggml-org/llama.cpp/issues/1437 |
| `-dev`, `--device` | `<dev1,dev2,..>` | `LLAMA_ARG_DEVICE` | ALL | comma-separated list of devices to use for offloading (none = don't offload) use --list-devices to see a list of available devices |
| `--list-devices` | *(bool)* | — | ALL | print list of available devices and exit |
| `-ot`, `--override-tensor` | `<tensor name pattern>=<buffer type>,...` | `LLAMA_ARG_OVERRIDE_TENSOR` | ALL | override tensor buffer type |
| `-cmoe`, `--cpu-moe` | *(bool)* | `LLAMA_ARG_CPU_MOE` | ALL | keep all Mixture of Experts (MoE) weights in the CPU |
| `-ncmoe`, `--n-cpu-moe` | `N` | `LLAMA_ARG_N_CPU_MOE` | ALL | keep the Mixture of Experts (MoE) weights of the first N layers in the CPU |
| `--moe-cache-mib` | `N` | `LLAMA_ARG_MOE_CACHE_MIB` | ALL | GPU cache size in MiB for the MoE experts kept in the CPU. with multiple GPUs, it is split among them like the layers (--tensor-split) (default: 0, disabled) |
| `--moe-cache-cpu-share` | `F` | `LLAMA_ARG_MOE_CACHE_CPU_SHARE` | ALL | share of the MoE cache misses that the CPU computes from the host experts instead of uploading them to the GPU once the cache is full, from 0 to 1 (default: %.2f) |
| `-ncffn`, `--n-cpu-ffn` | `N` | `LLAMA_ARG_N_CPU_FFN` | ALL | keep the dense FFN weights of the first N layers in the CPU (dense models; for MoE expert weights use --n-cpu-moe) |
| `-ngl`, `--gpu-layers`, `--n-gpu-layers` | `N` | `LLAMA_ARG_N_GPU_LAYERS` | ALL | max. number of layers to store in VRAM, either an exact number, 'auto', or 'all' (default: %s)autoall |
| `-sm`, `--split-mode` | `{none,layer,row,tensor}` | `LLAMA_ARG_SPLIT_MODE` | ALL | how to split the model across multiple GPUs, one of: - none: use one GPU only - layer (default): split layers and KV across GPUs (pipelined) - row: split weight across GPUs by rows (parallelized) - tensor: split weights and KV across GPUs (parallelized, EXPERIMENTAL) |
| `-ts`, `--tensor-split` | `N0,N1,N2,...` | `LLAMA_ARG_TENSOR_SPLIT` | ALL | fraction of the model to offload to each GPU, comma-separated list of proportions, e.g. 3,1 |
| `-mg`, `--main-gpu` | `INDEX` | `LLAMA_ARG_MAIN_GPU` | ALL | the GPU to use for the model (with split-mode = none), or for intermediate results and KV (with split-mode = row) (default: %d) |
| `-fit`, `--fit` | `[on|off]` | `LLAMA_ARG_FIT` | ALL | whether to adjust unset arguments to fit in device memory ('on' or 'off', default: '%s')onoff |
| `-fitp`, `--fit-print` | `[on|off]` | `LLAMA_ARG_FIT_ESTIMATE` | FIT_PARAMS | print the estimated required memory ('on' or 'off', default: '%s')onoff |
| `-fitt`, `--fit-target` | `MiB0,MiB1,MiB2,...` | `LLAMA_ARG_FIT_TARGET` | ALL | target margin per device for --fit, comma-separated list of values, single value is broadcast across all devices, default: %zu |
| `-fitc`, `--fit-ctx` | `N` | `LLAMA_ARG_FIT_CTX` | ALL | minimum ctx size that can be set by --fit option, default: % |
| `--check-tensors` | *(bool)* | — | ALL | check model tensor data for invalid values (default: %s)truefalse |
| `--override-kv` | `KEY=TYPE:VALUE,...` | — | ALL | advanced option to override model metadata by key. to specify multiple overrides, either use comma-separated values. types: int, float, bool, str. example: --override-kv tokenizer.ggml.add_bos_token=bool:false,tokenizer.ggml.add_eos_token=bool:false |
| `--op-offload` | *(bool)* | — | ALL | --no-op-offload |
| `--lora` | `FNAME` | — | COMMON, EXPORT_LORA | path to LoRA adapter (use comma-separated values to load multiple adapters) |
| `--lora-scaled` | `FNAME:SCALE,...` | — | COMMON, EXPORT_LORA | path to LoRA adapter with user defined scaling (format: FNAME:SCALE,...) note: use comma-separated values |
| `--control-vector` | `FNAME` | — | ALL | add a control vector note: use comma-separated values to add multiple control vectors |
| `--control-vector-scaled` | `FNAME:SCALE,...` | — | ALL | add a control vector with user defined scaling SCALE note: use comma-separated values (format: FNAME:SCALE,...) |
| `--control-vector-layer-range` | `START` | — | ALL | END |
| `-a`, `--alias` | `STRING` | `LLAMA_ARG_ALIAS` | SERVER | set model name aliases, comma-separated (to be used by API) |
| `--tags` | `STRING` | `LLAMA_ARG_TAGS` | SERVER | set model tags, comma-separated (informational, not used for routing) |
| `-m`, `--model` | `FNAME` | `LLAMA_ARG_MODEL` | COMMON, EXPORT_LORA, DOWNLOAD, TOKENIZE | model path from which to load base modelmodel path to load |
| `--ple`, `--shard` | `FNAME,...` | `LLAMA_ARG_SHARD` | COMMON | extra GGUF shards for the model, comma separated; may be given more than once paths may live anywhere, including on different drives; --ple is an alias for --shard |
| `-mu`, `--model-url` | `MODEL_URL` | `LLAMA_ARG_MODEL_URL` | COMMON, DOWNLOAD, TOKENIZE | model download url (default: unused) |
| `-dr`, `--docker-repo` | `[<repo>/]<model>[:quant]` | `LLAMA_ARG_DOCKER_REPO` | COMMON, DOWNLOAD, TOKENIZE | Docker Hub model repository. repo is optional, default to ai/. quant is optional, default to :latest. example: gemma3 (default: unused) |
| `-hf`, `-hfr`, `--hf-repo` | `<user>/<model>[:quant]` | `LLAMA_ARG_HF_REPO` | COMMON, DOWNLOAD, TOKENIZE | Hugging Face model repository; quant is optional, case-insensitive, default to Q4_K_M, or falls back to the first file in the repo if Q4_K_M doesn't exist. mmproj is also downloaded automatically if available. to disable, add --no-mmproj example: ggml-org/GLM-4.7-Flash-GGUF:Q4_K_M (default: unused) |
| `-hff`, `--hf-file` | `FILE` | `LLAMA_ARG_HF_FILE` | COMMON, DOWNLOAD, TOKENIZE | Hugging Face model file. If specified, it will override the quant in --hf-repo (default: unused) |
| `-hft`, `--hf-token` | `TOKEN` | `HF_TOKEN` | COMMON, DOWNLOAD, TOKENIZE | Hugging Face access token (default: value from HF_TOKEN environment variable) |
| `--mtp` | *(bool)* | — | DOWNLOAD | also download the multi-token prediction (MTP) head, if available (default: unused) |
| `--dflash` | *(bool)* | — | DOWNLOAD | also download the DFlash sidecar, if available (default: unused) |
| `--eagle3` | *(bool)* | — | DOWNLOAD | also download the Eagle3 sidecar, if available (default: unused) |
| `--context-file` | `FNAME` | — | RETRIEVAL | file to load context from (use comma-separated values to specify multiple files) |
| `--chunk-size` | `N` | — | RETRIEVAL | minimum length of embedded text chunks (default: %d) |
| `--chunk-separator` | `STRING` | — | RETRIEVAL | separator between chunks (default: '%s') |
| `--junk` | `N` | — | PASSKEY, PARALLEL | number of times to repeat the junk text (default: %d) |
| `--pos` | `N` | — | PASSKEY | position of the passkey in the junk text (default: %d) |
| `-o`, `--output`, `--output-file` | `FNAME` | — | IMATRIX, CVECTOR_GENERATOR, EXPORT_LORA, TTS, FINETUNE, RESULTS, EXPORT_GRAPH_OPS, CLI | output file (default: '%s') |
| `-ofreq`, `--output-frequency` | `N` | — | IMATRIX | output the imatrix every N iterations (default: %d) |
| `--output-format` | `{gguf,dat}` | — | IMATRIX | output format for imatrix file (default: %s)datgguf |
| `--save-frequency` | `N` | — | IMATRIX | save an imatrix copy every N iterations (default: %d) |
| `--process-output` | *(bool)* | — | IMATRIX | collect data for the output tensor (default: %s)truefalse |
| `--nextn` | *(bool)* | — | IMATRIX | collect data for MTP/NextN layers (default: %s)truefalse |
| `--ppl` | *(bool)* | — | IMATRIX | --no-ppl |
| `--chunk`, `--from-chunk` | `N` | — | IMATRIX | start processing the input from chunk N (default: %d) |
| `--show-statistics` | *(bool)* | — | IMATRIX | show imatrix statistics and then exit (default: %s)truefalse |
| `--parse-special` | *(bool)* | — | IMATRIX | parse special tokens (chat, tool, etc) (default: %s)truefalse |
| `--ids` | *(bool)* | — | TOKENIZE | only print the token IDs, in a Python-parseable list form like [1, 2, 3] (default: %s)truefalse |
| `--stdin` | *(bool)* | — | TOKENIZE | read the prompt from stdin (takes precedence over -f/--file and -p/--prompt) (default: %s)truefalse |
| `--no-bos` | *(bool)* | — | TOKENIZE | do not add a BOS token to the prompt, even if the model normally uses one (default: %s)truefalse |
| `--no-parse-special` | *(bool)* | — | TOKENIZE | do not parse special tokens (chat, tool, etc) (default: %s)truefalse |
| `--show-count` | *(bool)* | — | TOKENIZE | print the total number of tokens (default: %s)truefalse |
| `-pps` | *(bool)* | — | BENCH, PARALLEL | is the prompt shared across parallel sequences (default: %s)truefalse |
| `-tgs` | *(bool)* | — | BENCH, PARALLEL | is the text generation separated across the different sequences (default: %s)truefalse |
| `-npp` | `n0,n1,...` | — | BENCH | number of prompt tokens |
| `-ntg` | `n0,n1,...` | — | BENCH | number of text generation tokens |
| `-npl` | `n0,n1,...` | — | BENCH | number of parallel prompts |
| `--embd-normalize` | `N` | — | EMBEDDING, SERVER, DEBUG | normalisation for embeddings (default: %d) (-1=none, 0=max absolute int16, 1=taxicab, 2=euclidean, >2=p-norm) |
| `--embd-output-format` | `FORMAT` | — | EMBEDDING | empty = default, "array" = [[],[]...], "json" = openai style, "json+" = same "json" + cosine similarity matrix, "raw" = plain whitespace-delimited output (one embedding per line) |
| `--embd-separator` | `STRING` | — | EMBEDDING | separator of embeddings (default \ ) for example "<#sep#>" |
| `--cls-separator` | `STRING` | — | EMBEDDING | separator of classification sequences (default \ ) for example "<#seq#>" |
| `--host` | `HOST` | `LLAMA_ARG_HOST` | SERVER | IP addresses to listen on, comma-separated, or UNIX socket paths ending in .sock; with multiple TCP addresses, :: binds IPv6 only; overlapping addresses result in undefined behavior (default: %s) |
| `--port` | `PORT` | `LLAMA_ARG_PORT` | SERVER | port to listen (default: %d) |
| `--reuse-port` | *(bool)* | `LLAMA_ARG_REUSE_PORT` | SERVER | allow multiple sockets to bind to the same port (default: %s)enableddisabled |
| `--path` | `PATH` | `LLAMA_ARG_STATIC_PATH` | SERVER | path to serve static files from (default: %s) |
| `--cors-origins` | `ORIGINS` | `LLAMA_ARG_CORS_ORIGINS` | SERVER | comma-separated list of allowed origins for CORS (default: %s) if set to special value 'localhost', only allow same-origin requests (e.g. the built-in UI) |
| `--cors-methods` | `METHODS` | `LLAMA_ARG_CORS_METHODS` | SERVER | comma-separated list of allowed methods for CORS (default: %s) |
| `--cors-headers` | `HEADERS` | `LLAMA_ARG_CORS_HEADERS` | SERVER | comma-separated list of allowed headers for CORS (default: %s) |
| `--cors-credentials` | *(bool)* | `LLAMA_ARG_CORS_CREDENTIALS` | SERVER | --no-cors-credentials |
| `--api-prefix` | `PREFIX` | `LLAMA_ARG_API_PREFIX` | SERVER | prefix path the server serves from, without the trailing slash (default: %s) |
| `--ui-config`, `--webui-config` | `JSON` | `LLAMA_ARG_UI_CONFIG` | SERVER | JSON that provides default UI settings (overrides UI defaults) |
| `--ui-config-file`, `--webui-config-file` | `PATH` | `LLAMA_ARG_UI_CONFIG_FILE` | SERVER | JSON file that provides default UI settings (overrides UI defaults) |
| `--ui-mcp-proxy`, `--webui-mcp-proxy` | *(bool)* | `LLAMA_ARG_UI_MCP_PROXY` | SERVER | --no-ui-mcp-proxy--no-webui-mcp-proxy |
| `--ui-mcp-proxy-allow-private-urls` | *(bool)* | `LLAMA_ARG_UI_MCP_PROXY_ALLOW_PRIVATE_URLS` | SERVER | allow the MCP CORS proxy to reach local or private addresses (e.g. MCP servers on localhost or LAN) - anyone who can reach the proxy can then reach your local network (default: disabled, only public addresses) note: only has effect with --ui-mcp-proxy |
| `--tools` | `TOOL1,TOOL2,...` | `LLAMA_ARG_TOOLS` | SERVER | experimental: whether to enable built-in tools for AI agents - do not enable in untrusted environments (default: no tools) specify "all" to enable all tools available tools: read_file, file_glob_search, grep_search, exec_shell_command, write_file, edit_file, get_info note: for security reasons, this will limit --cors-origins to localhost by default |
| `--tools-runtime` | `OPTION` | `LLAMA_ARG_TOOLS_RUNTIME` | SERVER | experimental: run tools in a separate runtime environment (default: none, use host environment) available options: 'docker:<image>', 'podman:<image>': spin up a new container and reuse it for all invocations, clean up on server exit 'docker-container:<id>', 'podman-container:<id>': use an existing container by ID, won't stop on server exit 'ssh:<target>': run tools on a remote POSIX host over SSH, key-based auth and a trusted host key are required |
| `--allow-unauthenticated-tools` | *(bool)* | `LLAMA_ARG_ALLOW_UNAUTHENTICATED_TOOLS` | SERVER | allow server tools, MCP servers or MCP proxy on a non-loopback address without an API key - only for trusted networks (default: disabled) |
| `--mcp-servers-config` | `PATH` | `LLAMA_ARG_MCP_SERVERS_CONFIG` | SERVER | experimental: path to JSON file with MCP server definitions (Cursor-compatible format) - do not enable in untrusted environments (default: none) note: for security reasons, this will limit --cors-origins to localhost by default |
| `--mcp-servers-json` | `JSON` | `LLAMA_ARG_MCP_SERVERS_JSON` | SERVER | experimental: inline JSON with MCP server definitions (Cursor-compatible format) - do not enable in untrusted environments (default: none) note: for security reasons, this will limit --cors-origins to localhost by default |
| `-ag`, `--agent` | *(bool)* | `LLAMA_ARG_AGENT` | SERVER | -no-ag--no-agent |
| `--ui-agent` | *(bool)* | `LLAMA_ARG_UI_AGENT` | SERVER | enable agent mode in Llama Chat with nothing enabled on the server: the tools that run in the browser and MCP servers the browser reaches itself, no server tools and no MCP proxy (default: disabled) note: not needed with --agent, --tools or --ui-mcp-proxy, they enable agent mode in Llama Chat too |
| `--ui`, `--webui` | *(bool)* | `LLAMA_ARG_UI` | SERVER | --no-ui--no-webui |
| `--connect` | *(bool)* | `LLAMA_ARG_CONNECT` | SERVER | (experimental) open a peer-to-peer tunnel for server using llama-connect (default: %s)enableddisabled |
| `--connect-code` | `CODE` | `LLAMA_ARG_CONNECT_CODE` | SERVER | manually specify a 40-character code for --connect (default: generate a new one for each run) |
| `--embedding`, `--embeddings` | *(bool)* | `LLAMA_ARG_EMBEDDINGS` | SERVER, DEBUG | restrict to only support embedding use case; use only with dedicated embedding models (default: %s)enableddisabled |
| `--rerank`, `--reranking` | *(bool)* | `LLAMA_ARG_RERANKING` | SERVER | enable reranking endpoint on server (default: %s)disabled |
| `--api-key` | `KEY` | `LLAMA_API_KEY` | SERVER | API key to use for authentication, multiple keys can be provided as a comma-separated list (default: none) |
| `--api-key-file` | `FNAME` | `LLAMA_ARG_API_KEY_FILE` | SERVER | path to file containing API keys, one per line; lines starting with a hash are treated as comments (default: none) |
| `--ssl-key-file` | `FNAME` | `LLAMA_ARG_SSL_KEY_FILE` | SERVER | path to file a PEM-encoded SSL private key |
| `--ssl-cert-file` | `FNAME` | `LLAMA_ARG_SSL_CERT_FILE` | SERVER | path to file a PEM-encoded SSL certificate |
| `--chat-template-kwargs` | `STRING` | `LLAMA_ARG_CHAT_TEMPLATE_KWARGS` | SERVER, CLI | sets additional params for the json template parser, must be a valid json object string, e.g. '{"key1":"value1","key2":"value2"}' |
| `-to`, `--timeout` | `N` | `LLAMA_ARG_TIMEOUT` | SERVER | server read/write timeout in seconds (default: %d) |
| `--sse-ping-interval` | `N` | `LLAMA_ARG_SSE_PING_INTERVAL` | SERVER | server SSE ping interval in seconds (-1 = disabled, default: %d) |
| `--threads-http` | `N` | `LLAMA_ARG_THREADS_HTTP` | SERVER | number of threads used to process HTTP requests (default: %d) |
| `--cache-prompt` | *(bool)* | `LLAMA_ARG_CACHE_PROMPT` | SERVER | --no-cache-prompt |
| `--cache-reuse` | `N` | `LLAMA_ARG_CACHE_REUSE` | SERVER | min chunk size to attempt reusing from the cache via KV shifting, requires prompt caching to be enabled (default: %d) [(card)](https://ggml.ai/f0.png) |
| `--metrics` | *(bool)* | `LLAMA_ARG_ENDPOINT_METRICS` | SERVER | enable prometheus compatible metrics endpoint (default: %s)enableddisabled |
| `--props` | *(bool)* | `LLAMA_ARG_ENDPOINT_PROPS` | SERVER | enable changing global properties via POST /props (default: %s)enableddisabled |
| `--slots` | *(bool)* | `LLAMA_ARG_ENDPOINT_SLOTS` | SERVER | --no-slots |
| `--slot-save-path` | `PATH` | `LLAMA_ARG_SLOT_SAVE_PATH` | SERVER | path to save slot kv cache (default: disabled) |
| `--media-path` | `PATH` | — | SERVER | directory for loading local media files; files can be accessed via file:// URLs using relative paths (default: disabled) |
| `--media-allow-private-urls` | *(bool)* | `LLAMA_ARG_MEDIA_ALLOW_PRIVATE_URLS` | SERVER | allow http(s) media URLs (e.g. image_url) that point to local or private addresses (default: disabled, only public addresses) |
| `--models-dir` | `PATH` | `LLAMA_ARG_MODELS_DIR` | SERVER | directory containing models for the router server (default: disabled) |
| `--models-preset` | `PATH` | `LLAMA_ARG_MODELS_PRESET` | SERVER | path to INI file containing model presets for the router server (default: disabled) |
| `--models-max` | `N` | `LLAMA_ARG_MODELS_MAX` | SERVER | for router server, maximum number of models to load simultaneously (default: %d, 0 = unlimited) |
| `--models-memory-margin` | `N` | `LLAMA_ARG_MODELS_MEMORY_MARGIN` | SERVER | for router server, MiB of device memory to keep free per device, unload LRU models until a new one fits (default: %d, 0 = disabled) |
| `--models-autoload` | *(bool)* | `LLAMA_ARG_MODELS_AUTOLOAD` | SERVER | --no-models-autoload |
| `--jinja` | *(bool)* | `LLAMA_ARG_JINJA` | SERVER, COMPLETION, CLI, MTMD | --no-jinja |
| `--reasoning-format` | `FORMAT` | `LLAMA_ARG_THINK` | SERVER, COMPLETION, CLI | controls whether thought tags are allowed and/or extracted from the response, and in which format they're returned; one of: - none: leaves thoughts unparsed in `message.content` - deepseek: puts thoughts in `message.reasoning_content` - deepseek-legacy: keeps `<think>` tags in `message.content` while also populating `message.reasoning_content` (default: auto) |
| `-rea`, `--reasoning` | `[on|off|auto]` | `LLAMA_ARG_REASONING` | SERVER, COMPLETION, CLI | Use reasoning/thinking in the chat ('on', 'off', or 'auto', default: 'auto' (detect from template)) |
| `--reasoning-effort` | `LEVEL` | `LLAMA_ARG_REASONING_EFFORT` | SERVER, COMPLETION, CLI | reasoning effort level given to the chat template: 'default' to keep the template default, or a level such as 'minimal', 'low', 'medium', 'high', 'xhigh' or 'max' (default: default) |
| `--reasoning-budget` | `N` | `LLAMA_ARG_THINK_BUDGET` | SERVER, COMPLETION, CLI | token budget for thinking: -1 for unrestricted, 0 for immediate end, N>0 for token budget (default: -1) |
| `--reasoning-budget-message` | `MESSAGE` | `LLAMA_ARG_THINK_BUDGET_MESSAGE` | SERVER, COMPLETION, CLI | message injected before the end-of-thinking tag when reasoning budget is exhausted (default: none) |
| `--reasoning-preserve` | *(bool)* | `LLAMA_ARG_REASONING_PRESERVE` | SERVER, COMPLETION, CLI | --no-reasoning-preserve |
| `--chat-template` | `JINJA_TEMPLATE` | `LLAMA_ARG_CHAT_TEMPLATE` | COMPLETION, CLI, SERVER, MTMD | set custom jinja chat template (default: template taken from model's metadata) if suffix/prefix are specified, template will be disabled only commonly used templates are accepted (unless --jinja is set before this flag): list of built-in templates: %s |
| `--chat-template-file` | `JINJA_TEMPLATE_FILE` | `LLAMA_ARG_CHAT_TEMPLATE_FILE` | COMPLETION, CLI, SERVER | set custom jinja chat template file (default: template taken from model's metadata) if suffix/prefix are specified, template will be disabled only commonly used templates are accepted (unless --jinja is set before this flag): list of built-in templates: %s |
| `--skip-chat-parsing` | *(bool)* | `LLAMA_ARG_SKIP_CHAT_PARSING` | COMPLETION, CLI, SERVER | --no-skip-chat-parsing |
| `--prefill-assistant` | *(bool)* | `LLAMA_ARG_PREFILL_ASSISTANT` | SERVER | --no-prefill-assistant |
| `-sps`, `--slot-prompt-similarity` | `SIMILARITY` | — | SERVER | how much the prompt of a request must match the prompt of a slot in order to use that slot (default: %.2f, 0.0 = disabled) |
| `--lora-init-without-apply` | *(bool)* | — | SERVER | load LoRA adapters without applying them (apply later via POST /lora-adapters) (default: %s)enableddisabled |
| `--sleep-idle-seconds` | `SECONDS` | — | SERVER | number of seconds of idleness after which the server will sleep (default: %d; -1 = disabled) |
| `--simple-io` | *(bool)* | — | COMPLETION, CLI | use basic IO for better compatibility in subprocesses and limited consoles |
| `--positive-file` | `FNAME` | — | CVECTOR_GENERATOR | positive prompts file, one prompt per line (default: '%s') |
| `--negative-file` | `FNAME` | — | CVECTOR_GENERATOR | negative prompts file, one prompt per line (default: '%s') |
| `--pca-batch` | `N` | — | CVECTOR_GENERATOR | batch size used for PCA. Larger batch runs faster, but uses more memory (default: %d) |
| `--pca-iter` | `N` | — | CVECTOR_GENERATOR | number of iterations used for PCA (default: %d) |
| `--method` | `{pca, mean}` | — | CVECTOR_GENERATOR | dimensionality reduction method to be used (default: pca) |
| `--output-format` | `{md,jsonl}` | — | BENCH | output format for batched-bench results (default: md) |
| `--log-disable` | *(bool)* | — | ALL | Log disable |
| `--log-file` | `FNAME` | `LLAMA_ARG_LOG_FILE` | ALL | Log to file |
| `--log-jsonl` | *(bool)* | `LLAMA_ARG_LOG_JSONL` | ALL | --no-log-jsonl |
| `--log-prompts-dir` | `PATH` | — | SERVER, CLI | Log prompts to directory (auto-created if not present; only used for debugging, default: disabled) |
| `--log-colors` | `[on|off|auto]` | `LLAMA_ARG_LOG_COLORS` | ALL | Set colored logging ('on', 'off', or 'auto', default: 'auto') 'auto' enables colors when output is to a terminal |
| `-v`, `--verbose`, `--log-verbose` | *(bool)* | — | ALL | Set verbosity level to infinity (i.e. log all messages, useful for debugging) |
| `--offline` | *(bool)* | `LLAMA_ARG_OFFLINE` | COMMON, DOWNLOAD, TOKENIZE | Offline mode: forces use of cache, prevents network access |
| `-lv`, `--verbosity`, `--log-verbosity` | `N` | `LLAMA_ARG_LOG_VERBOSITY` | ALL | Set the verbosity threshold. Messages with a higher verbosity will be ignored. Values: - 0: generic output - 1: error - 2: warning - 3: info - 4: trace (more info) - 5: debug (default: %d) |
| `--log-prefix` | *(bool)* | `LLAMA_ARG_LOG_PREFIX` | ALL | --no-log-prefix |
| `--log-timestamps` | *(bool)* | `LLAMA_ARG_LOG_TIMESTAMPS` | ALL | --no-log-timestamps |
| `--spec-draft-hf`, `-hfd`, `-hfrd`, `--hf-repo-draft` | `<user>/<model>[:quant]` | `LLAMA_ARG_SPEC_DRAFT_HF_REPO` | SPECULATIVE, SERVER, CLI | Same as --hf-repo, but for the draft model (default: unused) |
| `--spec-draft-threads`, `-td`, `--threads-draft` | `N` | — | SPECULATIVE, SERVER, CLI | number of threads to use during generation (default: same as --threads) |
| `--spec-draft-threads-batch`, `-tbd`, `--threads-batch-draft` | `N` | — | SPECULATIVE, SERVER, CLI | number of threads to use during batch and prompt processing (default: same as --threads-draft) |
| `--spec-draft-cpu-mask`, `-Cd`, `--cpu-mask-draft` | `M` | — | SPECULATIVE, SERVER, CLI | Draft model CPU affinity mask. Complements cpu-range-draft (default: same as --cpu-mask) |
| `--spec-draft-cpu-range`, `-Crd`, `--cpu-range-draft` | `lo-hi` | — | SPECULATIVE, SERVER, CLI | Ranges of CPUs for affinity. Complements --cpu-mask-draft |
| `--spec-draft-cpu-strict`, `--cpu-strict-draft` | `<0|1>` | — | SPECULATIVE, SERVER, CLI | Use strict CPU placement for draft model (default: same as --cpu-strict) |
| `--spec-draft-prio`, `--prio-draft` | `N` | — | SPECULATIVE, SERVER, CLI | set draft process/thread priority : 0-normal, 1-medium, 2-high, 3-realtime (default: %d) |
| `--spec-draft-poll`, `--poll-draft` | `<0|1>` | — | SPECULATIVE, SERVER, CLI | Use polling to wait for draft model work (default: same as --poll) |
| `--spec-draft-cpu-mask-batch`, `-Cbd`, `--cpu-mask-batch-draft` | `M` | — | SPECULATIVE, SERVER, CLI | Draft model CPU affinity mask. Complements cpu-range-draft (default: same as --cpu-mask) |
| `--spec-draft-cpu-range-batch`, `-Crbd`, `--cpu-range-batch-draft` | `lo-hi` | — | SPECULATIVE | Ranges of CPUs for affinity. Complements --cpu-mask-draft-batch) |
| `--spec-draft-cpu-strict-batch`, `--cpu-strict-batch-draft` | `<0|1>` | — | SPECULATIVE, SERVER, CLI | Use strict CPU placement for draft model (default: --cpu-strict-draft) |
| `--spec-draft-prio-batch`, `--prio-batch-draft` | `N` | — | SPECULATIVE, SERVER, CLI | set draft process/thread priority : 0-normal, 1-medium, 2-high, 3-realtime (default: %d) |
| `--spec-draft-poll-batch`, `--poll-batch-draft` | `<0|1>` | — | SPECULATIVE, SERVER, CLI | Use polling to wait for draft model work (default: --poll-draft) |
| `--spec-draft-type-k`, `-ctkd`, `--cache-type-k-draft` | `TYPE` | `LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_K` | ALL | KV cache data type for K for the draft model allowed values: %s (default: %s) |
| `--spec-draft-type-v`, `-ctvd`, `--cache-type-v-draft` | `TYPE` | `LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_V` | ALL | KV cache data type for V for the draft model allowed values: %s (default: %s) |
| `--spec-draft-override-tensor`, `-otd`, `--override-tensor-draft` | `<tensor name pattern>=<buffer type>,...` | — | SPECULATIVE, SERVER, CLI | override tensor buffer type for draft model |
| `--spec-draft-cpu-moe`, `-cmoed`, `--cpu-moe-draft` | *(bool)* | `LLAMA_ARG_SPEC_DRAFT_CPU_MOE` | SPECULATIVE, SERVER, CLI | keep all Mixture of Experts (MoE) weights in the CPU for the draft model |
| `--spec-draft-n-cpu-moe`, `--spec-draft-ncmoe`, `-ncmoed`, `--n-cpu-moe-draft` | `N` | `LLAMA_ARG_SPEC_DRAFT_N_CPU_MOE` | SPECULATIVE, SERVER, CLI | keep the Mixture of Experts (MoE) weights of the first N layers in the CPU for the draft model |
| `--spec-draft-n-max` | `N` | `LLAMA_ARG_SPEC_DRAFT_N_MAX` | SPECULATIVE, LOOKUP, SERVER, CLI | number of tokens to draft for speculative decoding (default: %d) |
| `--spec-draft-n-min` | `N` | `LLAMA_ARG_SPEC_DRAFT_N_MIN` | SPECULATIVE, LOOKUP, SERVER, CLI | minimum number of draft tokens to use for speculative decoding (default: %d) |
| `--spec-draft-n-ubatch` | `N` | `LLAMA_ARG_SPEC_DRAFT_N_UBATCH` | SPECULATIVE, SERVER, CLI | physical maximum batch size of the draft context, use a smaller value to spare VRAM (default: %d - same as --n-ubatch) |
| `--spec-synth-len` | `L` | `LLAMA_ARG_SPEC_SYNTH_LEN` | SERVER, CLI | target mean synthetic acceptance length, including the target token (benchmarking only) |
| `--spec-synth-rates` | `P0,P1,...` | `LLAMA_ARG_SPEC_SYNTH_RATES` | SERVER, CLI | comma-separated unconditional per-position synthetic acceptance probabilities (benchmarking only) |
| `--spec-draft-p-split`, `--draft-p-split` | `P` | `LLAMA_ARG_SPEC_DRAFT_P_SPLIT` | SPECULATIVE, SERVER, CLI | speculative decoding split probability (default: %.2f) |
| `--spec-draft-p-min`, `--draft-p-min` | `P` | `LLAMA_ARG_SPEC_DRAFT_P_MIN` | SPECULATIVE, SERVER, CLI | minimum speculative decoding probability (greedy) (default: %.2f) |
| `--spec-draft-backend-sampling` | *(bool)* | `LLAMA_ARG_SPEC_DRAFT_BACKEND_SAMPLING` | SPECULATIVE, SERVER, CLI | --no-spec-draft-backend-sampling |
| `--spec-draft-sampling` | `{greedy,probabilistic}` | `LLAMA_ARG_SPEC_DRAFT_SAMPLING` | SPECULATIVE, SERVER, CLI | how the draft is sampled: greedy takes its argmax, probabilistic samples it and has the target verify by rejection sampling (default: %s)probabilisticgreedy |
| `--spec-draft-device`, `-devd`, `--device-draft` | `<dev1,dev2,..>` | — | SPECULATIVE, SERVER, CLI | comma-separated list of devices to use for offloading the draft model (none = don't offload, default: follows --device) use --list-devices to see a list of available devices |
| `--spec-draft-ngl`, `-ngld`, `--gpu-layers-draft`, `--n-gpu-layers-draft` | `N` | `LLAMA_ARG_N_GPU_LAYERS_DRAFT` | SPECULATIVE, SERVER, CLI | max. number of draft model layers to store in VRAM, either an exact number, 'auto', or 'all' (default: %s)autoall |
| `--spec-draft-model`, `-md`, `--model-draft` | `FNAME` | `LLAMA_ARG_SPEC_DRAFT_MODEL` | SPECULATIVE, SERVER, CLI, IMATRIX | draft model for speculative decoding (default: unused) |
| `--spec-type` | *(bool)* | `LLAMA_ARG_SPEC_TYPE` | SPECULATIVE, SERVER, CLI |  |
| `--spec-ngram-mod-n-min` | `N` | — | SPECULATIVE, SERVER, CLI | minimum number of ngram tokens to use for ngram-based speculative decoding (default: %d) |
| `--spec-ngram-mod-n-max` | `N` | — | SPECULATIVE, SERVER, CLI | maximum number of ngram tokens to use for ngram-based speculative decoding (default: %d) |
| `--spec-ngram-mod-n-match` | `N` | — | SPECULATIVE, SERVER, CLI | ngram-mod lookup length (default: %d) |
| `--spec-ngram-simple-size-n` | `N` | — | SPECULATIVE, SERVER, CLI | ngram size N for ngram-simple speculative decoding, length of lookup n-gram (default: %d) |
| `--spec-ngram-simple-size-m` | `N` | — | SPECULATIVE, SERVER, CLI | ngram size M for ngram-simple speculative decoding, length of draft m-gram (default: %d) |
| `--spec-ngram-simple-min-hits` | `N` | — | SPECULATIVE, SERVER, CLI | minimum hits for ngram-simple speculative decoding (default: %d) |
| `--spec-ngram-map-k-size-n` | `N` | — | SPECULATIVE, SERVER, CLI | ngram size N for ngram-map-k speculative decoding, length of lookup n-gram (default: %d) |
| `--spec-ngram-map-k-size-m` | `N` | — | SPECULATIVE, SERVER, CLI | ngram size M for ngram-map-k speculative decoding, length of draft m-gram (default: %d) |
| `--spec-ngram-map-k-min-hits` | `N` | — | SPECULATIVE, SERVER, CLI | minimum hits for ngram-map-k speculative decoding (default: %d) |
| `--spec-ngram-map-k4v-size-n` | `N` | — | SPECULATIVE, SERVER, CLI | ngram size N for ngram-map-k4v speculative decoding, length of lookup n-gram (default: %d) |
| `--spec-ngram-map-k4v-size-m` | `N` | — | SPECULATIVE, SERVER, CLI | ngram size M for ngram-map-k4v speculative decoding, length of draft m-gram (default: %d) |
| `--spec-ngram-map-k4v-min-hits` | `N` | — | SPECULATIVE, SERVER, CLI | minimum hits for ngram-map-k4v speculative decoding (default: %d) |
| `--draft`, `--draft-n`, `--draft-max` | `N` | `LLAMA_ARG_DRAFT_MAX` | SPECULATIVE, LOOKUP, SERVER, CLI | the argument has been removed. use --spec-draft-n-max or --spec-ngram-mod-n-max |
| `--draft-min`, `--draft-n-min` | `N` | `LLAMA_ARG_DRAFT_MIN` | SPECULATIVE, LOOKUP, SERVER, CLI | the argument has been removed. use --spec-draft-n-min or --spec-ngram-mod-n-min |
| `--spec-ngram-size-n` | `N` | — | SERVER | the argument has been removed. use the respective --spec-ngram-*-size-n or --spec-ngram-mod-n-match |
| `--spec-ngram-size-m` | `N` | — | SERVER | the argument has been removed. use the respective --spec-ngram-*-size-m |
| `--spec-ngram-min-hits` | `N` | — | SERVER | the argument has been removed. use the respective --spec-ngram-*-min-hits |
| `--tts-lang` | `FNAME` | — | TTS, SERVER | language (ISO 639-1) for audio generation see docs/multimodal/tts.md for per-model usage notes |
| `--tts-voice` | `VOICE` | — | TTS, SERVER | voice for audio generation (model-dependent) see docs/multimodal/tts.md for per-model usage notes |
| `--tts-speaker-file` | `FNAME` | — | TTS | speaker file path for audio generation |
| `--tts-speaker-text` | `TEXT` | — | TTS | transcript of --tts-speaker-file, for models that need it to clone the voice see docs/multimodal/tts.md for per-model usage notes |
| `--diffusion-steps` | `N` | — | DIFFUSION | number of diffusion steps (default: %d) |
| `--diffusion-visual` | *(bool)* | — | DIFFUSION | enable visual diffusion mode (show progressive generation) (default: %s)truefalse |
| `--diffusion-eps` | `F` | — | DIFFUSION | epsilon for timesteps (default: %.6f) |
| `--diffusion-algorithm` | `N` | — | DIFFUSION | diffusion algorithm: 0=DIFFUSION_ALGORITHM_ORIGIN, 1=DIFFUSION_ALGORITHM_ENTROPY_BASED, 2=DIFFUSION_ALGORITHM_MARGIN_BASED, 3=DIFFUSION_ALGORITHM_RANDOM, 4=DIFFUSION_ALGORITHM_CONFIDENCE_BASED (default: %d) |
| `--diffusion-alg-temp` | `F` | — | DIFFUSION | dream algorithm temperature (default: %.3f) |
| `--diffusion-block-length` | `N` | — | DIFFUSION | llada block length for generation (default: %d) |
| `--diffusion-cfg-scale` | `F` | — | DIFFUSION | llada classifier-free guidance scale (default: %.3f) |
| `--diffusion-add-gumbel-noise` | `F` | — | DIFFUSION | add gumbel noise to the logits if temp > 0.0 (default: %s)truefalse |
| `-lr`, `--learning-rate` | `ALPHA` | — | FINETUNE | adamw or sgd optimizer alpha (default: %.2g); note: sgd alpha recommended ~10x (no momentum) |
| `-lr-min`, `--learning-rate-min` | `ALPHA` | — | FINETUNE | (if >0) final learning rate after decay (if -decay-epochs is set, default=%.2g) |
| `-decay-epochs`, `--learning-rate-decay-epochs` | `ALPHA` | — | FINETUNE | (if >0) decay learning rate to -lr-min after this many epochs (exponential decay, default=%.2g) |
| `-wd`, `--weight-decay` | `WD` | — | FINETUNE | adamw or sgd optimizer weight decay (0 is off; recommend very small e.g. 1e-9) (default: %.2g). |
| `-val-split`, `--val-split` | `FRACTION` | — | FINETUNE | fraction of data to use as validation set for training (default: %.2g). |
| `-epochs`, `--epochs` | `N` | — | FINETUNE | optimizer max # of epochs (default: %d) |
| `-opt`, `--optimizer` | `sgd|adamw` | — | FINETUNE | adamw or sgd |
| `--check` | *(bool)* | — | RESULTS | check rather than generate results (default: %s)truefalse |
| `--save-logits` | *(bool)* | — | DEBUG | save final logits to files for verification (default: %s)truefalse |
| `--logits-output-dir` | `PATH` | — | DEBUG | directory for saving logits output files (default: %s) |
| `--tensor-filter` | `REGEX` | — | DEBUG | filter tensor names for debug output (regex pattern, can be specified multiple times) |
| `--embd-gemma-default` | *(bool)* | — | EMBEDDING, SERVER | use default EmbeddingGemma model (note: can download weights from the internet) |
| `--fim-qwen-1.5b-default` | *(bool)* | — | SERVER | use default Qwen 2.5 Coder 1.5B (note: can download weights from the internet) |
| `--fim-qwen-3b-default` | *(bool)* | — | SERVER | use default Qwen 2.5 Coder 3B (note: can download weights from the internet) |
| `--fim-qwen-7b-default` | *(bool)* | — | SERVER | use default Qwen 2.5 Coder 7B (note: can download weights from the internet) |
| `--fim-qwen-7b-spec` | *(bool)* | — | SERVER | use Qwen 2.5 Coder 7B + 0.5B draft for speculative decoding (note: can download weights from the internet) |
| `--fim-qwen-14b-spec` | *(bool)* | — | SERVER | use Qwen 2.5 Coder 14B + 0.5B draft for speculative decoding (note: can download weights from the internet) |
| `--fim-qwen-30b-default` | *(bool)* | — | SERVER | use default Qwen 3 Coder 30B A3B Instruct (note: can download weights from the internet) |
| `--gpt-oss-20b-default` | *(bool)* | — | SERVER, CLI | use gpt-oss-20b (note: can download weights from the internet) |
| `--gpt-oss-120b-default` | *(bool)* | — | SERVER, CLI | use gpt-oss-120b (note: can download weights from the internet) |
| `--vision-gemma-4b-default` | *(bool)* | — | SERVER, CLI | use Gemma 3 4B QAT (note: can download weights from the internet) |
| `--vision-gemma-12b-default` | *(bool)* | — | SERVER, CLI | use Gemma 3 12B QAT (note: can download weights from the internet) |
| `--spec-default` | *(bool)* | — | SERVER, CLI | enable default speculative decoding config |
