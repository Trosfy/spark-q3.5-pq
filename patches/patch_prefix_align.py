#!/usr/bin/env python3
"""spark-prefix-align: let vLLM prefix caching coexist with a DFlash drafter on a hybrid
GDN/Mamba target, by making hash-block resolution align-aware.

Root cause (see also patch_unify.py): with prefix caching ON,
``resolve_kv_cache_block_sizes`` (vllm/v1/core/kv_cache_utils.py) backs off to an LCM-based
``hash_block_size`` whenever ANY ``MambaSpec.block_size != cache_config.block_size``. The
``spark-dflash-unify`` patch scales the mamba group's block_size (to reconcile its page with
the ~2x-larger DFlash drafter page), so ``mamba.block != cache.block`` and the back-off fires.
``HybridKVCacheCoordinator`` then asserts ``every group.block % hash == 0``; with hash = LCM
(>= every block) that fails -> "block_size must be divisible by hash_block_size".

The GCD of the group block sizes (already computed a few lines down) divides EVERY group and is
the correct fine-hash granularity. The back-off's ``block != cache.block`` proxy is only meant to
disable fine hashing for GENUINELY non-align mamba (mamba_cache_mode != "align"); it misfires when
page-size unification merely scaled an ALIGN-mode mamba block up. This patch gates the back-off on
``mamba_cache_mode != "align"`` so align-mode configs fall through to the GCD path, which the
coordinator provably accepts (block % gcd == 0 always holds).

Requires ``--mamba-cache-mode align`` at serve time (that is what makes the guard skip the back-off).
Mechanism first shipped by Entrpi/qwen3.5-122B-A10B-on-spark (patch_prefix_align.py), adapted to our
AEON `ghcr.io/aeon-7/aeon-vllm-ultimate:latest` source. Idempotent, path-agnostic, AST-validated.
"""
import ast
import importlib.util
import pathlib
import sys

MARK = "spark-prefix-align"

spec = importlib.util.find_spec("vllm")
if spec is None or not spec.submodule_search_locations:
    print("[patch_prefix_align] ERROR: vllm not importable", flush=True)
    sys.exit(1)
target = pathlib.Path(spec.submodule_search_locations[0]) / "v1" / "core" / "kv_cache_utils.py"
src = target.read_text()

if MARK in src:
    print(f"[patch_prefix_align] already patched: {target}", flush=True)
    sys.exit(0)

OLD = """    # Mamba groups with block_size != cache_config.block_size
    # (mamba_cache_mode != "align") break divisibility; back off to the
    # scheduler block size.
    if any(
        isinstance(g.kv_cache_spec, MambaSpec)
        and g.kv_cache_spec.block_size != cache_config.block_size
        for g in groups
    ):
        return scheduler_block_size, scheduler_block_size"""

NEW = """    # spark-prefix-align: back off to the scheduler (LCM) block size ONLY when mamba is
    # genuinely non-align. A mamba group whose block_size != cache_config.block_size while
    # mamba_cache_mode == "align" just means page-size unification (spark-dflash-unify) scaled
    # the block up to match a larger DFlash drafter page; the GCD below still divides every
    # group, so fine hashing stays valid and the HybridKVCacheCoordinator divisibility assert
    # holds. Gating on the real mode fixes the buggy `block != cache.block` proxy.
    if getattr(cache_config, "mamba_cache_mode", "none") != "align" and any(
        isinstance(g.kv_cache_spec, MambaSpec)
        and g.kv_cache_spec.block_size != cache_config.block_size
        for g in groups
    ):
        return scheduler_block_size, scheduler_block_size"""

if OLD not in src:
    print(
        f"[patch_prefix_align] ERROR: anchor block not found in {target} — vLLM source "
        "differs from the AEON build this patch was written against. Re-derive the OLD/NEW "
        "blocks against resolve_kv_cache_block_sizes().",
        flush=True,
    )
    sys.exit(1)

new_src = src.replace(OLD, NEW, 1)
try:
    ast.parse(new_src)
except SyntaxError as e:
    print(f"[patch_prefix_align] ERROR: patched source does not parse: {e}", flush=True)
    sys.exit(1)

target.write_text(new_src)
committed = target.read_text()
ast.parse(committed)
assert MARK in committed, "marker missing after write"
print(f"[patch_prefix_align] patched OK (align-aware hash back-off): {target}", flush=True)
