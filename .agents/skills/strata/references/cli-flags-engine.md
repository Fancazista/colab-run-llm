# Complete Strata Engine Binary CLI Flags

Auto-extracted directly from `engine/src/*/*_main*.cpp` (commit `464a7bde8c67caf98a65a971fa8bc9856720941c`).
Total distinct engine CLI flags: **377**.

| Flag | Engine Binaries |
|---|---|
| `--ab` | hy4flash |
| `--ab-sab` | hy4flash |
| `--act` | ling32 |
| `--age-mix` | ling32 |
| `--all-logits` | hy4flash |
| `--batch` | glimmer, inkling2, q4lite |
| `--batch-check` | inkling2 |
| `--bench` | inkling2, nemochonk |
| `--bench-batch` | glimmer |
| `--bench-window` | q4lite |
| `--capacity` | glimmer |
| `--capture-dir` | q4lite |
| `--chat` | nemochonk |
| `--chunk` | hy4flash, inkling2, ling32, nemochonk, q4lite |
| `--clamp` | ling32 |
| `--configs` | ling32 |
| `--context` | hy4flash |
| `--conversation-cache-dir` | hy4flash, inkling2 |
| `--conversation-cache-gb` | inkling2 |
| `--conversation-cache-gib` | hy4flash |
| `--conversation-cache-min-tokens` | hy4flash |
| `--coverage` | ling32 |
| `--cpu` | inkling2 |
| `--cpu-coexec` | ling32 |
| `--cpu-ffn` | glimmer |
| `--cpu-threads` | concurrent, dsv41, inkling2, ling32, nemochonk |
| `--ctx` | glimmer, hy4flash, inkling2, ling32, nemochonk |
| `--cuda-graph` | nemochonk |
| `--decode-graphs` | dsv41, hy4flash |
| `--decode-rows` | ling32 |
| `--det` | hy4flash |
| `--device` | ling32, q4lite |
| `--devices` | hy4flash, inkling2 |
| `--dflash2` | q4lite |
| `--dfly-alloc-only` | hy4flash |
| `--dfly-override` | hy4flash |
| `--dfly-warm` | hy4flash |
| `--dist-len` | ling32 |
| `--dist-test` | ling32 |
| `--draft` | glimmer, hy4flash, inkling2, q4lite |
| `--draft-adapt` | inkling2 |
| `--draft-beam` | inkling2 |
| `--draft-cap` | q4lite |
| `--draft-conf` | q4lite |
| `--draft-cost` | inkling2 |
| `--draft-fallback` | q4lite |
| `--draft-k` | glimmer |
| `--draft-max` | hy4flash |
| `--draft-model` | hy4flash, q4lite |
| `--draft-plain` | inkling2 |
| `--draft-tap` | q4lite |
| `--draft-tokens` | hy4flash |
| `--draft-vocab` | q4lite |
| `--draft-window` | hy4flash |
| `--dspark` | dsv41, inkling2 |
| `--dspark-block` | dsv41 |
| `--dspark-conf` | dsv41 |
| `--dspark-depth` | dsv41 |
| `--dspark-gguf` | dsv41 |
| `--dual` | ling32 |
| `--dump` | hy4flash |
| `--dump-dfly-batch` | hy4flash |
| `--dump-dfly-gen` | hy4flash |
| `--dump-dfly-out` | hy4flash |
| `--dump-dfly-temp` | hy4flash |
| `--dump-hidden-jobs` | ling32 |
| `--dump-image` | dsv41 |
| `--dump-layer` | hy4flash |
| `--dump-logits` | dsv41 |
| `--dump-ref` | inkling2 |
| `--dump-taps` | nemochonk |
| `--elastic` | glimmer, nemochonk, q4lite |
| `--embed-host` | q4lite |
| `--encode-image` | dsv41, q4lite |
| `--engram` | dsv41, hy4flash |
| `--engram-cache-mib` | hy4flash |
| `--engram-meta` | dsv41 |
| `--eos` | dsv41, q4lite |
| `--ep-split` | inkling2 |
| `--exact` | ling32 |
| `--expert-frac` | q4lite |
| `--expert-order` | q4lite |
| `--expert-profile` | dsv41, nemochonk |
| `--expert-vram` | hy4flash |
| `--experts` | concurrent, dsv41 |
| `--export-tokenizer` | glimmer, hy4flash, inkling2, ling32 |
| `--fast-exp2` | glimmer |
| `--fast-jobs` | ling32 |
| `--fast-kernels` | inkling2 |
| `--features` | q4lite |
| `--file` | concurrent |
| `--force-dyn-slots` | ling32 |
| `--force-ram-ranks` | ling32 |
| `--force-ring-slots` | ling32 |
| `--force-vram-ranks` | ling32 |
| `--fuse-experts` | ling32 |
| `--gen` | hy4flash, inkling2, ling32, nemochonk, q4lite |
| `--genjobs` | ling32 |
| `--gguf` | hy4flash |
| `--gpu` | hy4flash, inkling2, q4lite |
| `--gpu-ids` | nemochonk |
| `--gpu-mode` | dsv41 |
| `--gpu-roles` | concurrent |
| `--gpus` | dsv41, glimmer, hy4flash, inkling2, nemochonk |
| `--graph` | ling32 |
| `--help` | dsv41, glimmer, inkling2, nemochonk |
| `--hidden-decode` | ling32 |
| `--host` | nemochonk |
| `--host-selector` | glimmer |
| `--hw-ram-gib` | ling32 |
| `--hw-vram-gib` | ling32 |
| `--ids` | dsv41, glimmer, ling32, nemochonk, q4lite |
| `--ids-file` | q4lite |
| `--image` | hy4flash, ling32, nemochonk |
| `--image-cache-dir` | glimmer |
| `--image-cache-disk-days` | glimmer |
| `--image-cache-disk-mib` | glimmer |
| `--image-cache-mib` | glimmer |
| `--image-max-pixels` | hy4flash |
| `--images` | dsv41 |
| `--index-topk` | hy4flash |
| `--info` | glimmer, hy4flash, inkling2, ling32, nemochonk, q4lite |
| `--invariance` | ling32 |
| `--io-qd` | ling32 |
| `--jobs` | glimmer, ling32, q4lite |
| `--jobs-out` | glimmer |
| `--kda` | ling32 |
| `--kda-chunk` | ling32 |
| `--kld-eval` | inkling2 |
| `--knobs16` | hy4flash |
| `--kv` | glimmer, hy4flash, inkling2, ling32, nemochonk, q4lite |
| `--kv-dtype` | inkling2 |
| `--kv-init` | glimmer, ling32, nemochonk |
| `--kv-init-cells` | q4lite |
| `--kv-offload` | inkling2 |
| `--kv-prealloc` | inkling2 |
| `--kv-spill-dir` | glimmer |
| `--kv-swa` | glimmer |
| `--la-nomask` | ling32 |
| `--latent` | ling32 |
| `--latent-emul` | ling32 |
| `--layer-out` | ling32 |
| `--layer-split` | dsv41, hy4flash, inkling2 |
| `--layers-for` | ling32 |
| `--load-only` | hy4flash |
| `--lock-mapped` | ling32 |
| `--logits-rows` | ling32 |
| `--lookahead` | ling32 |
| `--lookahead-json` | ling32 |
| `--lookup` | nemochonk, q4lite |
| `--lookup-cons` | q4lite |
| `--lookup-max-t` | nemochonk, q4lite |
| `--lookup-sizes` | q4lite |
| `--loop` | q4lite |
| `--loop-adapter` | q4lite |
| `--loop-coda` | q4lite |
| `--loop-file` | q4lite |
| `--loop-passes` | q4lite |
| `--map-experts` | ling32 |
| `--margins` | hy4flash |
| `--max-context` | dsv41, glimmer, hy4flash, inkling2, q4lite |
| `--max-ctx` | q4lite |
| `--max-tokens` | glimmer, q4lite |
| `--min-p` | glimmer, hy4flash, nemochonk |
| `--miss` | ling32 |
| `--mla-blocks` | hy4flash |
| `--mla-exp-slab` | ling32 |
| `--mla-hipx` | ling32 |
| `--mla-hipx-slab` | ling32 |
| `--mla-inv` | hy4flash |
| `--mla-kernel` | ling32 |
| `--mla-prefill` | ling32 |
| `--mm-runs` | ling32 |
| `--mmap-experts` | dsv41 |
| `--mmproj` | dsv41, glimmer, hy4flash, nemochonk |
| `--mmproj-ram` | glimmer |
| `--model` | dsv41, glimmer, hy4flash, inkling2, ling32, nemochonk, q4lite |
| `--moe-q8` | ling32 |
| `--mpi-experts` | hy4flash |
| `--mtp` | hy4flash, ling32, nemochonk, q4lite |
| `--mtp-adaptive` | nemochonk |
| `--mtp-auto` | ling32 |
| `--mtp-conf` | q4lite |
| `--mtp-depth` | nemochonk |
| `--mtp-dir` | nemochonk |
| `--mtp-draft-vocab` | q4lite |
| `--mtp-gguf` | nemochonk |
| `--mtp-max-t` | q4lite |
| `--mtp-q4-selftest` | q4lite |
| `--mtp-sample` | nemochonk |
| `--mtp-screen` | q4lite |
| `--mtp-tail` | q4lite |
| `--mtp-vocab` | q4lite |
| `--multi-check` | dsv41 |
| `--n` | dsv41 |
| `--native` | hy4flash, inkling2, q4lite |
| `--newline-id` | ling32 |
| `--no-anti-loop` | inkling2 |
| `--no-decode-graphs` | hy4flash |
| `--no-dual` | ling32 |
| `--no-engram` | hy4flash |
| `--no-expert-cache` | dsv41 |
| `--no-fuse-router` | ling32 |
| `--no-graph` | ling32 |
| `--no-index` | hy4flash |
| `--no-kda-par` | ling32 |
| `--no-mla-hipx` | ling32 |
| `--no-mtp-screen` | q4lite |
| `--no-s8-packed` | ling32 |
| `--no-selfcheck` | ling32 |
| `--no-span` | ling32 |
| `--no-tc16` | glimmer |
| `--no-tier-tc-moe` | ling32 |
| `--num-draft` | q4lite |
| `--out` | hy4flash, ling32, q4lite |
| `--overlap` | nemochonk |
| `--pack` | dsv41, hy4flash |
| `--pack-info` | dsv41 |
| `--par-test` | q4lite |
| `--parallel` | dsv41, glimmer, hy4flash, inkling2, q4lite |
| `--parity-m` | hy4flash |
| `--pdl` | ling32 |
| `--peer-auto` | nemochonk |
| `--peer-device` | nemochonk |
| `--peer-direct` | nemochonk |
| `--plan` | ling32 |
| `--plan-table` | ling32 |
| `--ple-gguf` | q4lite |
| `--ple-io` | q4lite |
| `--port` | nemochonk |
| `--pp` | nemochonk |
| `--prefetch` | ling32 |
| `--prefetch-width` | ling32 |
| `--prefill-chunk` | dsv41, glimmer |
| `--prefill-fp8` | glimmer |
| `--prefill-prefetch` | ling32 |
| `--prefill-yield-tokens` | q4lite |
| `--probe-cap` | ling32 |
| `--prof` | hy4flash |
| `--prof2` | hy4flash |
| `--profile` | glimmer, ling32, q4lite |
| `--profile-ops` | glimmer |
| `--profile-readonly` | dsv41 |
| `--profile-run` | dsv41 |
| `--promote` | nemochonk |
| `--prompt` | nemochonk |
| `--prompt-ids` | inkling2 |
| `--prompt-len` | inkling2 |
| `--prompts` | q4lite |
| `--qsa-lsa` | q4lite |
| `--ram-budget-gib` | ling32 |
| `--ram-budget-mib` | q4lite |
| `--ram-experts-gb` | hy4flash, inkling2 |
| `--ram-reserve-mib` | q4lite |
| `--rdna23-selftest` | q4lite |
| `--reasoning` | nemochonk |
| `--regrow` | ling32 |
| `--repeats` | nemochonk |
| `--reps` | q4lite |
| `--reserve-mib` | dsv41 |
| `--resident-experts` | hy4flash |
| `--ring-check` | inkling2 |
| `--ring-slots` | q4lite |
| `--sampler-test` | dsv41 |
| `--save-logits` | hy4flash |
| `--score` | dsv41 |
| `--score-out` | dsv41 |
| `--seed` | dsv41, glimmer, hy4flash, ling32, nemochonk, q4lite |
| `--selfcheck` | inkling2, ling32 |
| `--serve` | dsv41, glimmer, hy4flash, inkling2, ling32, nemochonk, q4lite |
| `--serve-stdio` | glimmer |
| `--served-model-name` | nemochonk |
| `--session-reuse` | hy4flash |
| `--size` | dsv41 |
| `--skip-tau` | ling32 |
| `--slot-cache-mib` | inkling2 |
| `--slots` | inkling2, q4lite |
| `--span` | ling32 |
| `--span-max` | ling32 |
| `--spec` | ling32, q4lite |
| `--spec-adaptive` | ling32 |
| `--spec-block` | ling32 |
| `--spec-check` | hy4flash, inkling2 |
| `--spec-cut` | hy4flash |
| `--spec-debug` | hy4flash |
| `--spec-eager` | q4lite |
| `--spec-early` | hy4flash |
| `--spec-eval` | dsv41 |
| `--spec-exact` | hy4flash |
| `--spec-fixed` | hy4flash |
| `--spec-host` | q4lite |
| `--spec-inv` | hy4flash |
| `--spec-k` | hy4flash |
| `--spec-nodraft` | hy4flash |
| `--spec-oracle` | ling32 |
| `--spec-oracle-err` | ling32 |
| `--spec-rv` | hy4flash |
| `--spec-sabotage` | hy4flash |
| `--spec-sweep` | ling32 |
| `--spec-tree` | hy4flash |
| `--specmoeoff-selftest` | q4lite |
| `--split` | nemochonk |
| `--split-layer` | glimmer |
| `--ssd-cache` | dsv41 |
| `--ssd-experts` | hy4flash, inkling2 |
| `--ssd-policy` | dsv41 |
| `--stop` | ling32 |
| `--suffix` | glimmer |
| `--suffix-draft` | q4lite |
| `--suffix-lookahead` | dsv41 |
| `--system` | nemochonk |
| `--tail-calib` | inkling2 |
| `--tail-cfgs` | inkling2 |
| `--tail-chunk` | inkling2 |
| `--tail-gen` | inkling2 |
| `--tail-gen-out` | inkling2 |
| `--tail-kl` | inkling2 |
| `--tail-only` | inkling2 |
| `--tail-out` | inkling2 |
| `--tail-role-token` | inkling2 |
| `--tail-skip` | hy4flash |
| `--tail-stop` | inkling2 |
| `--tc` | ling32 |
| `--tc-mode` | ling32 |
| `--tc-moe` | ling32 |
| `--temp` | glimmer, inkling2, ling32, nemochonk, q4lite |
| `--temperature` | dsv41, hy4flash |
| `--test-pin-limit-mib` | q4lite |
| `--tg` | nemochonk |
| `--threads` | dsv41, inkling2 |
| `--tier` | ling32 |
| `--tier-pool` | ling32 |
| `--tier-tc-moe` | ling32 |
| `--tokens` | hy4flash, ling32 |
| `--top` | q4lite |
| `--top-k` | glimmer, hy4flash, ling32, nemochonk, q4lite |
| `--top-p` | glimmer, hy4flash, ling32, nemochonk, q4lite |
| `--topk` | ling32 |
| `--tp` | dsv41 |
| `--trace-m` | hy4flash |
| `--trace-mut` | hy4flash |
| `--trace-off` | hy4flash |
| `--tree` | q4lite |
| `--turbo` | inkling2 |
| `--turbo-max` | inkling2 |
| `--turbo-ssd` | ling32 |
| `--turbo-ssd-threshold` | ling32 |
| `--usage-profile` | q4lite |
| `--usage-swaps` | q4lite |
| `--verbose` | dsv41 |
| `--verify-hash` | inkling2 |
| `--version` | dsv41, glimmer, hy4flash, inkling2, ling32, nemochonk, q4lite |
| `--vision` | dsv41, hy4flash, inkling2, ling32, q4lite |
| `--vision-device` | ling32, q4lite |
| `--vision-dump` | ling32 |
| `--vision-encode` | ling32 |
| `--vision-hold` | ling32 |
| `--vision-idle` | ling32, q4lite |
| `--vision-idle-s` | inkling2 |
| `--vision-lazy` | dsv41 |
| `--vision-max-pixels` | ling32, q4lite |
| `--vision-mode` | dsv41, glimmer, hy4flash |
| `--vision-reader` | inkling2 |
| `--vision-reserve-mib` | q4lite |
| `--vision-resident` | dsv41 |
| `--vision-shard` | hy4flash |
| `--vision-threads` | ling32 |
| `--vram-budget` | q4lite |
| `--vram-budget-gib` | ling32 |
| `--vram-cap-mib` | q4lite |
| `--vram-experts` | dsv41 |
| `--vram-experts-gb` | hy4flash, inkling2, nemochonk |
| `--vram-reserve` | q4lite |
| `--vram-reserve-gb` | nemochonk |
| `--vram-reserve-mib` | inkling2, q4lite |
| `--window` | dsv41 |
| `-h` | dsv41, glimmer, inkling2, nemochonk |
