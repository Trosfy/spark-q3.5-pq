# spark-q3.5-pq — AEON vLLM + two in-place patches for Qwen3.5-122B-A10B PrismaQuant + DFlash.
#
# 1. spark-dflash-unify (patch_unify.py): enables DFlash at all — the checkpoint otherwise dies in
#    KV-cache init with `assert new_spec.page_size_bytes == max_page_size`
#    (kv_cache_utils.py::unify_kv_cache_spec_page_size).
# 2. spark-prefix-align (patch_prefix_align.py): lets PREFIX CACHING coexist with DFlash+hybrid-mamba.
#    Without it, prefix caching ON trips `block_size must be divisible by hash_block_size`
#    (HybridKVCacheCoordinator), because unify scales the mamba block and resolve_kv_cache_block_sizes
#    wrongly backs off to an LCM hash. Requires `--mamba-cache-mode align` at serve time.
#    See each patches/*.py for the full root cause.
#
# Thin derived image: no from-source vLLM build. Applies both patches in place and self-verifies
# (AST-parse) at build time (no GPU needed to build).

ARG BASE=ghcr.io/aeon-7/aeon-vllm-ultimate:latest
FROM ${BASE}

COPY patches/patch_unify.py /opt/spark-q3.5-pq/patch_unify.py
COPY patches/patch_prefix_align.py /opt/spark-q3.5-pq/patch_prefix_align.py

# Apply + self-validate (AST-parse). Fails the build if an anchor block is gone
# (base image drifted) or the result doesn't parse.
RUN python3 /opt/spark-q3.5-pq/patch_unify.py \
 && python3 /opt/spark-q3.5-pq/patch_prefix_align.py

LABEL spark.fork="spark-q3.5-pq" \
      spark.patch="spark-dflash-unify+spark-prefix-align" \
      spark.base="ghcr.io/aeon-7/aeon-vllm-ultimate:latest" \
      spark.purpose="Qwen3.5-122B-A10B PrismaQuant + DFlash speculative decoding + prefix caching"
