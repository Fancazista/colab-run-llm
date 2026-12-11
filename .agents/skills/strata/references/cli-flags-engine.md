# Complete Strata Engine Binary CLI Flags

Auto-extracted directly from `engine/src/*/*_main*.cpp` (commit `7db50583baa0cb355bcb156cd51651260c771546`).
Total distinct engine CLI flags: **284**.

| Flag | Engine Binaries |
|---|---|
| `--ab` | hy4flash |
| `--ab-sab` | hy4flash |
| `--act` | ling32 |
| `--age-mix` | ling32 |
| `--all-logits` | hy4flash |
| `--batch` | inkling2, q4lite |
| `--batch-check` | inkling2 |
| `--bench` | inkling2 |
| `--bench-window` | q4lite |
| `--capture-dir` | q4lite |
| `--chunk` | hy4flash, inkling2, ling32, q4lite |
| `--clamp` | ling32 |
| `--configs` | ling32 |
| `--conversation-cache-dir` | hy4flash, inkling2 |
| `--conversation-cache-gb` | inkling2 |
| `--conversation-cache-gib` | hy4flash |
| `--conversation-cache-min-tokens` | hy4flash |
| `--coverage` | ling32 |
| `--cpu` | inkling2 |
| `--cpu-coexec` | ling32 |
| `--cpu-threads` | concurrent, inkling2, ling32 |
| `--ctx` | hy4flash, inkling2, ling32 |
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
| `--draft` | hy4flash, inkling2, q4lite |
| `--draft-adapt` | inkling2 |
| `--draft-beam` | inkling2 |
| `--draft-cap` | q4lite |
| `--draft-conf` | q4lite |
| `--draft-cost` | inkling2 |
| `--draft-fallback` | q4lite |
| `--draft-model` | q4lite |
| `--draft-plain` | inkling2 |
| `--draft-tap` | q4lite |
| `--draft-vocab` | q4lite |
| `--dspark` | inkling2 |
| `--dual` | ling32 |
| `--dump` | hy4flash |
| `--dump-dfly-batch` | hy4flash |
| `--dump-dfly-gen` | hy4flash |
| `--dump-dfly-out` | hy4flash |
| `--dump-dfly-temp` | hy4flash |
| `--dump-hidden-jobs` | ling32 |
| `--dump-layer` | hy4flash |
| `--dump-ref` | inkling2 |
| `--elastic` | q4lite |
| `--embed-host` | q4lite |
| `--encode-image` | q4lite |
| `--engram` | hy4flash |
| `--engram-cache-mib` | hy4flash |
| `--eos` | q4lite |
| `--ep-split` | inkling2 |
| `--exact` | ling32 |
| `--expert-frac` | q4lite |
| `--expert-order` | q4lite |
| `--experts` | concurrent |
| `--export-tokenizer` | hy4flash, inkling2 |
| `--fast-jobs` | ling32 |
| `--fast-kernels` | inkling2 |
| `--features` | q4lite |
| `--file` | concurrent |
| `--force-dyn-slots` | ling32 |
| `--force-ram-ranks` | ling32 |
| `--force-ring-slots` | ling32 |
| `--force-vram-ranks` | ling32 |
| `--fuse-experts` | ling32 |
| `--gen` | hy4flash, inkling2, ling32, q4lite |
| `--genjobs` | ling32 |
| `--gpu` | hy4flash, inkling2, q4lite |
| `--gpu-roles` | concurrent |
| `--gpus` | hy4flash, inkling2 |
| `--graph` | ling32 |
| `--help` | inkling2 |
| `--hidden-decode` | ling32 |
| `--hw-ram-gib` | ling32 |
| `--hw-vram-gib` | ling32 |
| `--ids` | ling32, q4lite |
| `--ids-file` | q4lite |
| `--image` | hy4flash, ling32 |
| `--image-max-pixels` | hy4flash |
| `--index-topk` | hy4flash |
| `--info` | hy4flash, inkling2, q4lite |
| `--invariance` | ling32 |
| `--io-qd` | ling32 |
| `--jobs` | ling32, q4lite |
| `--kda` | ling32 |
| `--kda-chunk` | ling32 |
| `--kld-eval` | inkling2 |
| `--knobs16` | hy4flash |
| `--kv` | hy4flash, inkling2, q4lite |
| `--kv-dtype` | inkling2 |
| `--kv-init` | ling32 |
| `--kv-init-cells` | q4lite |
| `--kv-offload` | inkling2 |
| `--kv-prealloc` | inkling2 |
| `--la-nomask` | ling32 |
| `--latent` | ling32 |
| `--latent-emul` | ling32 |
| `--layer-out` | ling32 |
| `--layer-split` | hy4flash, inkling2 |
| `--layers-for` | ling32 |
| `--load-only` | hy4flash |
| `--lock-mapped` | ling32 |
| `--logits-rows` | ling32 |
| `--lookahead` | ling32 |
| `--lookahead-json` | ling32 |
| `--lookup` | q4lite |
| `--lookup-cons` | q4lite |
| `--lookup-max-t` | q4lite |
| `--lookup-sizes` | q4lite |
| `--loop` | q4lite |
| `--loop-adapter` | q4lite |
| `--loop-coda` | q4lite |
| `--loop-file` | q4lite |
| `--loop-passes` | q4lite |
| `--map-experts` | ling32 |
| `--margins` | hy4flash |
| `--max-context` | hy4flash, inkling2, q4lite |
| `--max-ctx` | q4lite |
| `--max-tokens` | q4lite |
| `--min-p` | hy4flash |
| `--miss` | ling32 |
| `--mla-blocks` | hy4flash |
| `--mla-exp-slab` | ling32 |
| `--mla-hipx` | ling32 |
| `--mla-hipx-slab` | ling32 |
| `--mla-inv` | hy4flash |
| `--mla-kernel` | ling32 |
| `--mla-prefill` | ling32 |
| `--mm-runs` | ling32 |
| `--model` | hy4flash, inkling2, ling32, q4lite |
| `--moe-q8` | ling32 |
| `--mpi-experts` | hy4flash |
| `--mtp` | ling32, q4lite |
| `--mtp-auto` | ling32 |
| `--mtp-conf` | q4lite |
| `--mtp-draft-vocab` | q4lite |
| `--mtp-max-t` | q4lite |
| `--mtp-q4-selftest` | q4lite |
| `--mtp-screen` | q4lite |
| `--mtp-tail` | q4lite |
| `--mtp-vocab` | q4lite |
| `--native` | hy4flash, inkling2, q4lite |
| `--newline-id` | ling32 |
| `--no-anti-loop` | inkling2 |
| `--no-dual` | ling32 |
| `--no-engram` | hy4flash |
| `--no-fuse-router` | ling32 |
| `--no-graph` | ling32 |
| `--no-index` | hy4flash |
| `--no-kda-par` | ling32 |
| `--no-mla-hipx` | ling32 |
| `--no-mtp-screen` | q4lite |
| `--no-s8-packed` | ling32 |
| `--no-selfcheck` | ling32 |
| `--no-span` | ling32 |
| `--no-tier-tc-moe` | ling32 |
| `--num-draft` | q4lite |
| `--out` | hy4flash, ling32, q4lite |
| `--par-test` | q4lite |
| `--parallel` | inkling2, q4lite |
| `--parity-m` | hy4flash |
| `--pdl` | ling32 |
| `--plan` | ling32 |
| `--plan-table` | ling32 |
| `--ple-gguf` | q4lite |
| `--ple-io` | q4lite |
| `--prefetch` | ling32 |
| `--prefetch-width` | ling32 |
| `--prefill-prefetch` | ling32 |
| `--prefill-yield-tokens` | q4lite |
| `--prof` | hy4flash |
| `--prof2` | hy4flash |
| `--profile` | ling32, q4lite |
| `--prompt-ids` | inkling2 |
| `--prompt-len` | inkling2 |
| `--prompts` | q4lite |
| `--qsa-lsa` | q4lite |
| `--ram-budget-gib` | ling32 |
| `--ram-budget-mib` | q4lite |
| `--ram-experts-gb` | hy4flash, inkling2 |
| `--ram-reserve-mib` | q4lite |
| `--rdna23-selftest` | q4lite |
| `--regrow` | ling32 |
| `--reps` | q4lite |
| `--ring-check` | inkling2 |
| `--ring-slots` | q4lite |
| `--save-logits` | hy4flash |
| `--seed` | hy4flash, ling32, q4lite |
| `--selfcheck` | inkling2 |
| `--serve` | hy4flash, inkling2, ling32, q4lite |
| `--session-reuse` | hy4flash |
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
| `--ssd-experts` | hy4flash, inkling2 |
| `--stop` | ling32 |
| `--suffix-draft` | q4lite |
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
| `--temp` | inkling2, ling32, q4lite |
| `--temperature` | hy4flash |
| `--test-pin-limit-mib` | q4lite |
| `--threads` | inkling2 |
| `--tier` | ling32 |
| `--tier-pool` | ling32 |
| `--tier-tc-moe` | ling32 |
| `--tokens` | hy4flash, ling32 |
| `--top` | q4lite |
| `--top-k` | hy4flash, ling32, q4lite |
| `--top-p` | hy4flash, ling32, q4lite |
| `--topk` | ling32 |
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
| `--verify-hash` | inkling2 |
| `--version` | hy4flash, inkling2, q4lite |
| `--vision` | hy4flash, inkling2, ling32, q4lite |
| `--vision-device` | ling32, q4lite |
| `--vision-dump` | ling32 |
| `--vision-hold` | ling32 |
| `--vision-idle` | ling32, q4lite |
| `--vision-idle-s` | inkling2 |
| `--vision-max-pixels` | ling32, q4lite |
| `--vision-reader` | inkling2 |
| `--vision-reserve-mib` | q4lite |
| `--vision-threads` | ling32 |
| `--vram-budget` | q4lite |
| `--vram-budget-gib` | ling32 |
| `--vram-cap-mib` | q4lite |
| `--vram-experts-gb` | hy4flash, inkling2 |
| `--vram-reserve` | q4lite |
| `--vram-reserve-mib` | inkling2, q4lite |
| `-h` | inkling2 |
