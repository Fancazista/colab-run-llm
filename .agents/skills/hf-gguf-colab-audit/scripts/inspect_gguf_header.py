#!/usr/bin/env python3
"""Inspect Hugging Face GGUF v3 headers via HTTP Range requests for exact VRAM breakdown."""

from __future__ import annotations

import json
import struct
import sys
import urllib.request

TYPE_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
FMT_MAP = {
    0: "<B",
    1: "<b",
    2: "<H",
    3: "<h",
    4: "<I",
    5: "<i",
    6: "<f",
    7: "<?",
    10: "<Q",
    11: "<q",
    12: "<d",
}
META_KEYS = (
    "architecture",
    "block_count",
    "embedding_length",
    "expert",
    "head_count",
    "context_length",
    "file_type",
    "nextn",
    "mtp",
    "ngram",
    "ple",
    "ssm",
    "full_attention",
    "projection_dim",
    "projector_type",
    "vocab_size",
)


def _find_meta_value(meta: dict[str, object], suffix: str) -> object | None:
    for k, v in meta.items():
        if k == suffix or k.endswith(f".{suffix}"):
            return v
    return None


def check_cross_repo_compat(
    target_meta: dict[str, object],
    aux_meta: dict[str, object],
    kind: str,
) -> tuple[bool, list[str]]:
    """Validate GGUF header metadata compatibility between target weights and a cross-repo auxiliary artifact."""
    errors: list[str] = []
    t_arch = _find_meta_value(target_meta, "architecture")
    t_embd = _find_meta_value(target_meta, "embedding_length")
    t_vocab = _find_meta_value(target_meta, "vocab_size")

    if kind == "mmproj":
        proj_dim = _find_meta_value(aux_meta, "projection_dim")
        if t_embd is not None and proj_dim is not None and proj_dim != t_embd:
            errors.append(
                f"mmproj projection_dim ({proj_dim}) != target embedding_length ({t_embd})"
            )
    elif kind == "mtp":
        a_arch = _find_meta_value(aux_meta, "architecture")
        a_embd = _find_meta_value(aux_meta, "embedding_length")
        a_vocab = _find_meta_value(aux_meta, "vocab_size")
        if t_arch is not None and a_arch is not None and a_arch != t_arch:
            errors.append(f"mtp architecture ({a_arch}) != target architecture ({t_arch})")
        if t_embd is not None and a_embd is not None and a_embd != t_embd:
            errors.append(f"mtp embedding_length ({a_embd}) != target embedding_length ({t_embd})")
        if t_vocab is not None and a_vocab is not None and a_vocab != t_vocab:
            errors.append(f"mtp vocab_size ({a_vocab}) != target vocab_size ({t_vocab})")
    elif kind == "ple":
        a_arch = _find_meta_value(aux_meta, "architecture")
        a_embd = _find_meta_value(aux_meta, "embedding_length")
        if t_arch is not None and a_arch is not None and a_arch != t_arch:
            errors.append(f"ple architecture ({a_arch}) != target architecture ({t_arch})")
        if t_embd is not None and a_embd is not None and a_embd != t_embd:
            errors.append(f"ple embedding_length ({a_embd}) != target embedding_length ({t_embd})")
    else:
        errors.append(f"Unknown auxiliary artifact kind: {kind!r}")

    return (len(errors) == 0, errors)


def fetch_json(url: str) -> object:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def fetch_range(url: str, max_bytes: int) -> bytes:
    req = urllib.request.Request(
        url, headers={"User-Agent": "Mozilla/5.0", "Range": f"bytes=0-{max_bytes - 1}"}
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read()


def parse_gguf_header(
    data: bytes,
) -> tuple[int, int, dict[str, object], list[tuple[str, tuple[int, ...], int, int]], int]:
    if data[:4] != b"GGUF":
        raise ValueError(f"Invalid GGUF magic: {data[:4]!r}")
    pos = 4
    version, tensor_count, kv_count = struct.unpack_from("<IQQ", data, pos)
    pos += 20

    def read_str() -> str:
        nonlocal pos
        n = struct.unpack_from("<Q", data, pos)[0]
        pos += 8
        s = data[pos : pos + n].decode("utf-8", errors="replace")
        pos += n
        return s

    def read_val(t: int) -> object:
        nonlocal pos
        if t == 8:
            return read_str()
        if t == 9:
            elem_t, n = struct.unpack_from("<IQ", data, pos)
            pos += 12
            if elem_t in TYPE_SIZES:
                pos += TYPE_SIZES[elem_t] * n
                return f"<array[{n}]>"
            for _ in range(n):
                read_val(elem_t)
            return f"<array_complex[{n}]>"
        val = struct.unpack_from(FMT_MAP[t], data, pos)[0]
        pos += TYPE_SIZES[t]
        return val

    meta: dict[str, object] = {}
    for _ in range(kv_count):
        k = read_str()
        t = struct.unpack_from("<I", data, pos)[0]
        pos += 4
        v = read_val(t)
        if any(mk in k for mk in META_KEYS):
            meta[k] = v

    tensors: list[tuple[str, tuple[int, ...], int, int]] = []
    for _ in range(tensor_count):
        name = read_str()
        n_dims = struct.unpack_from("<I", data, pos)[0]
        pos += 4
        dims = struct.unpack_from(f"<{n_dims}Q", data, pos)
        pos += 8 * n_dims
        ttype, offset = struct.unpack_from("<IQ", data, pos)
        pos += 12
        tensors.append((name, dims, ttype, offset))

    return version, tensor_count, meta, tensors, pos


def main(argv: list[str]) -> int:
    if len(argv) < 2 or argv[1] in ("-h", "--help"):
        print(
            "Usage:\n"
            "  python inspect_gguf_header.py <owner/repo> [file1.gguf ...]\n"
            "  python inspect_gguf_header.py --check-compat <kind:mmproj|mtp|ple> <target_repo> <target_file> <aux_repo> <aux_file>",
            file=sys.stderr,
        )
        return 0 if (len(argv) >= 2 and argv[1] in ("-h", "--help")) else 2

    if argv[1] == "--check-compat":
        if len(argv) != 7:
            print(
                "ERROR: --check-compat requires: <kind> <target_repo> <target_file> <aux_repo> <aux_file>",
                file=sys.stderr,
            )
            return 2
        _, _, kind, t_repo, t_file, a_repo, a_file = argv
        t_raw = fetch_range(
            f"https://huggingface.co/{t_repo}/resolve/main/{t_file}", 4 * 1024 * 1024
        )
        a_raw = fetch_range(
            f"https://huggingface.co/{a_repo}/resolve/main/{a_file}", 4 * 1024 * 1024
        )
        _, _, t_meta, _, _ = parse_gguf_header(t_raw)
        _, _, a_meta, _, _ = parse_gguf_header(a_raw)
        ok, errs = check_cross_repo_compat(t_meta, a_meta, kind)
        print(json.dumps({"compatible": ok, "kind": kind, "errors": errs}, indent=2))
        return 0 if ok else 1

    repo = argv[1]
    targets = argv[2:]
    tree = fetch_json(f"https://huggingface.co/api/models/{repo}/tree/main?recursive=true")
    sizes: dict[str, int] = {}
    print(f"=== HF Tree: {repo} ===")
    for item in sorted(tree, key=lambda x: x.get("path", "")):
        if item.get("type") != "file":
            continue
        path = item["path"]
        sz = item.get("lfs", {}).get("size", item.get("size", 0))
        sizes[path] = sz
        if path.endswith(".gguf"):
            print(f"  {sz:13d} B | {sz / 1073741824:7.3f} GiB | {path}")

    for fname in targets:
        if fname not in sizes:
            print(f"\n[WARN] File not found in repo: {fname}")
            continue
        total_sz = sizes[fname]
        url = f"https://huggingface.co/{repo}/resolve/main/{fname}"
        data = fetch_range(url, 12 * 1024 * 1024)
        ver, tc, meta, tensors, hdr_end = parse_gguf_header(data)
        data_start = (hdr_end + 31) // 32 * 32
        data_len = total_sz - data_start
        tensors.sort(key=lambda x: x[3])

        exps_bytes = 0
        exps_layers: set[int] = set()
        non_exps: list[tuple[int, str, tuple[int, ...], int]] = []
        for idx, (name, dims, tt, off) in enumerate(tensors):
            nxt = tensors[idx + 1][3] if idx + 1 < len(tensors) else data_len
            sz = max(0, nxt - off)
            if "ffn_" in name and "_exps" in name:
                exps_bytes += sz
                parts = name.split(".")
                if len(parts) > 1 and parts[0] == "blk" and parts[1].isdigit():
                    exps_layers.add(int(parts[1]))
            else:
                non_exps.append((sz, name, dims, tt))

        lazy_bytes = sum(
            sz
            for sz, name, _, _ in non_exps
            if "per_layer_token_embd" in name or sz > 5 * 1073741824
        )
        res_other = sum(
            sz
            for sz, name, _, _ in non_exps
            if not ("per_layer_token_embd" in name or sz > 5 * 1073741824)
        )
        resident_total = res_other + exps_bytes

        print(
            f"\n=== {fname} (GGUF v{ver}, tensors={tc}, disk={total_sz / 1073741824:.3f} GiB) ==="
        )
        for k in sorted(meta):
            print(f"  {k}: {meta[k]}")
        print(f"  lazy/on-demand: {lazy_bytes / 1073741824:.3f} GiB")
        print(f"  non-expert resident: {res_other / 1073741824:.3f} GiB")
        per_layer_mib = (exps_bytes / max(1, len(exps_layers))) / 1048576
        print(
            f"  ffn_*_exps ({len(exps_layers)}L): {exps_bytes / 1073741824:.3f} GiB ({per_layer_mib:.1f} MiB/layer)"
        )
        print(f"  TOTAL RESIDENT VRAM: {resident_total / 1073741824:.3f} GiB")
        if fname.lower().startswith("mtp-") or "mtp" in fname.lower():
            print(f"  sidecar layer indices: {sorted(exps_layers)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
