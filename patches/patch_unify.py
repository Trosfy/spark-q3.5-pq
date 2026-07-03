#!/usr/bin/env python3
"""spark-dflash-unify — let a DFlash drafter's attention KV spec unify with a
hybrid GDN/Mamba target's *padded* page size, instead of dying on
``assert new_spec.page_size_bytes == max_page_size`` in
``vllm/v1/core/kv_cache_utils.py::unify_kv_cache_spec_page_size``.

Root cause (Qwen3.5-122B-A10B PrismaQuant + z-lab/Qwen3.5-122B-A10B-DFlash):

  * The 122B target's full-attention layers carry 2 KV heads x head_dim 256
    -> 2048 B/token of KV (BF16). vLLM's hybrid setup pads the Mamba/GDN state
    page UP to exactly the *target's* attention page and freezes it via
    ``mamba_page_size_padded``. That padded value becomes ``max_page_size``.
  * The DFlash drafter is a *separate* transformer with 8 KV heads x head_dim
    128 -> 4096 B/token (2x the target's per-token KV). Its attention KV group
    enters the spec dict only AFTER the mamba page is frozen. ``unify_...`` then
    tries to reconcile it purely by scaling ``block_size`` -- but because the
    max page is a padded, non-block-linear number on the *target's* finer
    lattice, the drafter's coarser 2x lattice can't land on it. The scaled page
    misses ``max_page_size`` and the equality assert fires -> engine init dies.

  * Qwen3.6-27B PrismaAURA + z-lab/Qwen3.6-27B-DFlash is immune ONLY because its
    target (4 x 256 = 1024) and drafter (8 x 128 = 1024) have identical per-token
    KV pages -> same lattice -> the drafter always unifies exactly. It is not a
    general DFlash+Mamba incompatibility; it is this specific head-geometry
    mismatch. MTP is unaffected (it adds no new attention geometry).

Fix (mechanism first documented by Entrpi/qwen3.5-122B-A10B-on-spark, adapted to
our AEON `ghcr.io/aeon-7/aeon-vllm-ultimate:latest` source): keep the SCALED
block_size AND pad the sub-1% remainder via ``page_size_padded=max_page_size`` --
exactly what ``get_kv_cache_groups`` already does for HiddenStateCacheSpec layers.
Strides stay correct (block_size is properly scaled); only the page tail is padded.
Padding was measured at ~0.3-0.5% of the drafter KV page: negligible waste.

Idempotent, path-agnostic (resolves vllm via importlib), self-validating (AST-parses
the result before committing the write). Safe to re-run.
"""
import ast
import importlib.util
import pathlib
import sys

MARK = "spark-dflash-unify"

spec = importlib.util.find_spec("vllm")
if spec is None or not spec.submodule_search_locations:
    print("[patch_unify] ERROR: vllm not importable — is this running inside the image?", flush=True)
    sys.exit(1)
root = pathlib.Path(spec.submodule_search_locations[0])
target = root / "v1" / "core" / "kv_cache_utils.py"

src = target.read_text()

if MARK in src:
    print(f"[patch_unify] already patched: {target}", flush=True)
    sys.exit(0)

OLD = """            new_spec = replace(layer_spec, block_size=new_block_size)
            assert new_spec.page_size_bytes == max_page_size
            new_kv_cache_spec[layer_name] = new_spec"""

NEW = """            new_spec = replace(layer_spec, block_size=new_block_size)
            if new_spec.page_size_bytes != max_page_size:
                # spark-dflash-unify: max_page_size is a *padded* hybrid-Mamba page
                # (mamba_page_size_padded, pinned to the target's attention page).
                # A DFlash drafter whose per-token KV differs from the target's
                # (e.g. 8x128 vs 2x256 on Qwen3.5-122B) sits on a coarser lattice,
                # so block_size scaling alone lands just under max_page_size. Keep
                # the scaled block_size AND pad the <1% remainder, as
                # get_kv_cache_groups does for HiddenStateCacheSpec. (Dropping the
                # scaling would mis-stride the drafter KV and tank accept length.)
                new_spec = replace(
                    layer_spec,
                    block_size=new_block_size,
                    page_size_padded=max_page_size,
                )
            assert new_spec.page_size_bytes == max_page_size
            new_kv_cache_spec[layer_name] = new_spec"""

if OLD not in src:
    print(
        f"[patch_unify] ERROR: anchor block not found in {target} — vLLM source "
        "differs from the AEON build this patch was written against. Re-derive the "
        "OLD/NEW blocks against the current unify_kv_cache_spec_page_size().",
        flush=True,
    )
    sys.exit(1)

new_src = src.replace(OLD, NEW, 1)

# Fail loudly on any syntax error BEFORE writing.
try:
    ast.parse(new_src)
except SyntaxError as e:
    print(f"[patch_unify] ERROR: patched source does not parse: {e}", flush=True)
    sys.exit(1)

target.write_text(new_src)

# Re-read and re-validate the committed file.
committed = target.read_text()
ast.parse(committed)
assert MARK in committed, "marker missing after write"
print(f"[patch_unify] patched OK (scaled-block + pad-remainder): {target}", flush=True)
