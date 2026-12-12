import glob
import json
from pathlib import Path

import jsonschema
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
SCHEMA = json.loads((REPO_ROOT / "profiles" / "schema.json").read_text(encoding="utf-8"))
PROFILE_PATHS = sorted(glob.glob(str(REPO_ROOT / "profiles" / "*" / "*.yaml")))

USABLE_VRAM = {
    "t4_16gb": 15.0,
    "v100_16gb": 16.0,
    "l4_24gb": 22.5,
    "a100_40gb": 39.5,
    "a100_80gb": 79.5,
    "h100_80gb": 79.5,
}

MIN_MARGIN = {
    "t4_16gb": 2.0,
    "v100_16gb": 2.0,
    "l4_24gb": 2.0,
    "a100_40gb": 2.5,
    "a100_80gb": 3.0,
    "h100_80gb": 3.0,
}

DYNAMIC_FLAGS = ("--lazy-mode", "--cache-ram", "--load-mode", "-t", "-tb")


@pytest.mark.parametrize("profile_path", PROFILE_PATHS)
def test_profile_schema_and_guardrails(profile_path: str) -> None:
    data = yaml.safe_load(Path(profile_path).read_text(encoding="utf-8"))
    jsonschema.validate(instance=data, schema=SCHEMA)

    if data.get("variant") == "cvec-uncensored":
        assert data.get("control_vector_filename"), (
            f"{profile_path}: variant 'cvec-uncensored' must declare control_vector_filename"
        )

    cvec_range = data.get("control_vector_layer_range")
    if cvec_range is not None:
        assert cvec_range[0] <= cvec_range[1], (
            f"{profile_path}: control_vector_layer_range {cvec_range} must have start <= end"
        )

    for tier, modes in data["tiers"].items():
        for mode, cfg in modes.items():
            if not cfg.get("supported"):
                continue

            margin = USABLE_VRAM[tier] - cfg["estimated_vram_gb"]
            assert margin >= MIN_MARGIN[tier], (
                f"{profile_path} {tier}.{mode}: margin {margin:.2f} GiB < {MIN_MARGIN[tier]} GiB"
            )

            extra_flags = cfg.get("extra_flags", [])
            for flag in DYNAMIC_FLAGS:
                assert flag not in extra_flags, (
                    f"{profile_path} {tier}.{mode}: hardcoded dynamic flag {flag} (managed by autotune.py)"
                )

            assert not any(
                f == "--cvec-mode" or f.startswith("--cvec-mode=") for f in extra_flags
            ), (
                f"{profile_path} {tier}.{mode}: Strata-only --cvec-mode is not supported by upstream llama-server"
            )

            assert "-ot" not in extra_flags, (
                f"{profile_path} {tier}.{mode}: fragile -ot regex found; use --n-cpu-moe"
            )

            if tier == "l4_24gb":
                assert "-b" in extra_flags and "-ub" in extra_flags, (
                    f"{profile_path} {tier}.{mode}: l4_24gb must specify -b and -ub"
                )

    strata = data.get("strata")
    if strata is not None:
        for tier, modes in strata["tiers"].items():
            for mode, cfg in modes.items():
                if not cfg.get("supported"):
                    continue
                margin = USABLE_VRAM[tier] - cfg["estimated_vram_gb"]
                assert margin >= MIN_MARGIN[tier], (
                    f"{profile_path} strata.{tier}.{mode}: margin {margin:.2f} GiB < {MIN_MARGIN[tier]} GiB"
                )
