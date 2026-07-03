# spark-q3.5-pq — AEON vLLM + `spark-dflash-unify` patch

> **This is a thin fork of a container image, not a from-source engine build.**
> Base: [`ghcr.io/aeon-7/aeon-vllm-ultimate:latest`](https://github.com/AEON-7/vllm-ultimate-dgx-spark)
> (vLLM 0.23.0, from-source for GB10/sm_121a). This fork adds **one** ~12-line
> Python patch on top: `patches/patch_unify.py`. Built image: `vllm-aeon-q3.5-pq:latest`.

## What it fixes

Speculative decoding (**DFlash**) on the **Qwen3.5-122B-A10B PrismaQuant** reasoner
checkpoint (`rdtand/Qwen3.5-122B-A10B-PrismaQuant-4.75bit-vllm`) dies during KV-cache
init on **both** stock AEON and `vllm-node:next` with:

```
File ".../vllm/v1/core/kv_cache_utils.py", in unify_kv_cache_spec_page_size
    assert new_spec.page_size_bytes == max_page_size
AssertionError  ->  RuntimeError: Engine core initialization failed.
```

This is a real vLLM bug, **not** a PrismaQuant problem and **not** a general
DFlash+Mamba incompatibility — the same stack works on Qwen3.6-27B PrismaAURA.

## Root cause (one paragraph)

vLLM's hybrid setup pads the Mamba/GDN state page **up to the target model's
attention page** and freezes it via `mamba_page_size_padded` — computed from the
target's KV geometry, **before** any speculative drafter's KV group exists. The
122B target's full-attention layers use **2 KV heads × head_dim 256 = 2048 B/token**
(BF16). The `z-lab/Qwen3.5-122B-A10B-DFlash` drafter is a *separate* transformer
with **8 KV heads × 128 = 4096 B/token = 2× the target's per-token KV**. When its
attention KV group enters the spec dict later, `unify_kv_cache_spec_page_size`
tries to reconcile it by scaling `block_size` only — but the padded max page sits
on the target's finer lattice, and the drafter's 2×-coarser lattice can't land on
it exactly. The equality assert fires.

**Why AURA-27B is immune:** its target (4×256 = 1024) and drafter (8×128 = 1024)
have *identical* per-token KV pages → same lattice → the drafter always unifies
exactly. Pure head-geometry coincidence. MTP is unaffected (adds no new attention
geometry, so the group set stays uniform and `unify_…` early-returns).

Full derivation (source line refs + byte arithmetic) in `patches/patch_unify.py`.
Independently corroborated by `Entrpi/qwen3.5-122B-A10B-on-spark`'s `patch_unify2.py`,
which hit the identical wall with the same drafter and fixed it the same way.

## The fix

Keep the **scaled `block_size`** AND pad the sub-1% remainder via
`page_size_padded=max_page_size` — exactly what `get_kv_cache_groups` already does
for `HiddenStateCacheSpec` layers. Strides stay correct; only the page tail is
padded (~0.3–0.5% waste on the drafter KV page, negligible). The patch is
idempotent, path-agnostic (resolves vLLM via `importlib`), and AST-validates the
result before writing.

## Build

```bash
docker build -t vllm-aeon-q3.5-pq:latest .
# Applies + self-verifies the patch at build time; no GPU required to build.
```

## Serve / validate

Via the spark-recipes guarded launcher (holds the GPU lock, admission-checks):

```bash
cd ~/projects/personal/spark-recipes
./gpu-gate.sh recipes/qwen3.5-122b-prismaquant-dflash-aeon-patched-bench.yaml --solo
```

Recipe: `spark-recipes/recipes/qwen3.5-122b-prismaquant-dflash-aeon-patched-bench.yaml`
(smoke config: `max_model_len 65536`, `k=6`; raise toward native 262144 once it
loads clean). Success = engine reaches `/health` 200 instead of the assertion.

## Provenance / rebuild

The patch is written against AEON `:latest`'s exact `unify_kv_cache_spec_page_size`
source. If the base image drifts and the anchor block moves, the build **fails
loudly** (`anchor block not found`) rather than silently no-op'ing — re-derive the
`OLD`/`NEW` blocks in `patches/patch_unify.py` against the new source and rebuild.
