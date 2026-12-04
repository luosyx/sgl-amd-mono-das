# SPDX-License-Identifier: Apache-2.0
"""Ordinary batched V4.1 Flash decode on a single gfx938 TP8 group."""

from types import SimpleNamespace

import torch
from sglang.srt.monokernels.spec import (
    DeviceLimits,
    Feature,
    MonoSpec,
    Numerics,
    NumericsKind,
    Requirements,
)

from sgl_amd_mono.common.peer import PeerBuffer
from sgl_amd_mono.deepseek_v41 import HF_CONFIG
from sgl_amd_mono.deepseek_v41.spec import _boundary_out, _Built

from . import collective, k1, k2, k2i
from .device import MAX_BATCH, SCRATCH_BYTES

SGLANG_READS = {
    "srt/monokernels/spec.py": (
        "DeviceLimits",
        "Feature",
        "MonoSpec",
        "Numerics",
        "NumericsKind",
        "Requirements",
    ),
    "srt/model_executor/cuda_graph_config.py": ("Backend",),
    "srt/arg_groups/fields/disagg.py": (
        "disaggregation_mode",
        "disaggregation_transfer_backend",
    ),
    "srt/distributed/parallel_state.py": ("get_tp_group", "cpu_group", "rank_in_group"),
    "srt/model_executor/forward_context.py": (
        "get_attn_backend",
        "get_token_to_kv_pool",
    ),
    "srt/mem_cache/deepseek_v4_memory_pool.py": (
        "get_swa_raw_buffer",
        "get_swa_key_page_size",
        "get_swa_key_layout",
        "get_extra_key_buffer",
        "get_extra_key_layout",
        "get_extra_key_page_size",
        "get_index_k_with_scale_buffer",
    ),
    "srt/layers/attention/deepseek_v4_backend.py": (
        "forward_low_ratio_sources",
        "get_swa_out_cache_loc",
        "core_metadata",
        "sparse_page_indices",
        "sparse_topk_lengths",
        "sparse_raw_indices",
        "candidate_indexer",
        "candidate_metadata",
        "c1_indexer_metadata",
        "c2_indexer_metadata",
        "swa_page_indices",
        "swa_topk_lengths",
    ),
    "srt/layers/attention/dsv4/low_ratio_backend_hip.py": (
        "low_ratio_decode_rows_are_identity",
        "low_ratio_decode_rows_fit_candidate_span",
    ),
    "srt/layers/attention/dsv4/metadata.py": (
        "compressed_seq_lens",
        "page_table",
        "compressed_page_size",
        "max_compressed_seq_len",
    ),
    "srt/layers/attention/dsv4/dsv41_sparse.py": (
        "wq_b",
        "weights_proj",
        "head_weights_raw",
        "head_weight_scale",
        "rope_head_dim",
        "is_candidate_source",
        "uses_candidates",
        "candidate_topk_blocks",
        "candidate_block_size",
    ),
    "srt/layers/attention/dsv4/candidate_indexer_lightop.py": (
        "_block_table",
        "phys_blocks",
        "valid_lens",
    ),
    "kernels/ops/attention/dsv4/fp4_indexer_rope_hcu.py": (
        "index_q_rope_pack_weights_hcu",
    ),
    "kernels/ops/attention/dsv4/topk.py": ("topk_transform_paged",),
    "srt/layers/engram.py": ("layer_hash_index", "Engram.forward(forward_batch)"),
    "srt/models/deepseek_v4.py": (
        "n_local_heads",
        "fuse_wqa_wkv",
        "attn_sink",
        "freqs_cis",
        "softmax_scale",
        "hc_attn_fn",
        "hc_ffn_fn",
        "hc_post",
        "q_head_norm",
        "wo_a",
        "wo_b",
        "wq_b",
        "wq_a",
        "wqkv_a",
        "wkv",
        "q_norm",
        "kv_norm",
    ),
}


def _scale(module):
    for name in ("weight_scale_inv", "weight_scale"):
        scale = getattr(module, name, None)
        if scale is not None:
            return scale
    raise ValueError(f"{type(module).__name__} has no channel-wise scale")


def _matrix(w, scale, rows, cols):
    if w.ndim == 2 and w.shape == (cols, rows) and not w.is_contiguous():
        w = w.T
    if (
        w.numel() != rows * cols
        or w.shape[-1] != cols
        or w.dtype != torch.float8_e4m3fn
    ):
        raise ValueError(
            f"expected channel-wise E4M3FN [{rows},{cols}], got {w.dtype} {w.shape}"
        )
    if scale.dtype != torch.float32 or scale.numel() != rows:
        raise ValueError(
            f"expected {rows} FP32 scales, got {scale.dtype} {scale.shape}"
        )
    return w.reshape(rows, cols).contiguous(), scale.reshape(rows).contiguous()


def _weights(layer, rank):
    a, m = layer.self_attn, layer.mlp
    e = m.experts
    packed, down = e.w13_weight, e.w2_weight
    gs, ds = e.w13_weight_scale, e.w2_weight_scale
    n = packed.shape[0]
    if (
        n not in (384, 385)
        or packed.shape[1:] != (576, 5120)
        or down.shape != (n, 5120, 288)
        or packed.dtype != torch.float8_e4m3fn
        or down.dtype != packed.dtype
        or gs.numel() != n * 576
        or ds.numel() != n * 5120
        or gs.dtype != torch.float32
        or ds.dtype != torch.float32
        or not all(t.is_contiguous() for t in (packed, down, gs, ds))
    ):
        raise ValueError(
            f"unsupported expert shard or scale layout: {packed.shape}, {down.shape}, {gs.shape}, {ds.shape}"
        )
    # Parameters are owned by the model. Construct the pointer table without
    # materializing the 385 experts a second time in HBM.
    table = []
    for i in range(n):
        gu = packed[i].data_ptr()
        scale = gs[i].data_ptr()
        table.append(
            [
                gu,
                scale,
                gu + 288 * 5120,
                scale + 288 * 4,
                down[i].data_ptr(),
                ds[i].data_ptr(),
            ]
        )
    keep = []
    if n == 384:
        shared = m.shared_experts
        gu, gu_s = _matrix(
            shared.gate_up_proj.weight, _scale(shared.gate_up_proj), 576, 5120
        )
        dw, dw_s = _matrix(shared.down_proj.weight, _scale(shared.down_proj), 5120, 288)
        table.append(
            [
                gu.data_ptr(),
                gu_s.data_ptr(),
                gu[288:].data_ptr(),
                gu_s[288:].data_ptr(),
                dw.data_ptr(),
                dw_s.data_ptr(),
            ]
        )
        keep.extend((gu, gu_s, dw, dw_s))
    if a.fuse_wqa_wkv:
        qa, qs = _matrix(a.wqkv_a.weight, _scale(a.wqkv_a), 1792, 5120)
    else:
        aw, aws = _matrix(a.wq_a.weight, _scale(a.wq_a), 1280, 5120)
        kw, kws = _matrix(a.wkv.weight, _scale(a.wkv), 512, 5120)
        qa, qs = torch.cat((aw, kw)), torch.cat((aws, kws))
    wb, wbs = _matrix(a.wq_b.weight, _scale(a.wq_b), 4096, 1280)
    oa, oas = _matrix(a.wo_a.weight, _scale(a.wo_a), 1024, 4096)
    ob, obs = _matrix(a.wo_b.weight, _scale(a.wo_b), 5120, 1024)
    sink = a.attn_sink.detach().reshape(-1)
    if sink.numel() == 64:
        sink = sink[rank * 8 : (rank + 1) * 8]
    if (
        sink.numel() != 8
        or a.freqs_cis.dtype != torch.complex64
        or a.q_head_norm is not None
        and a.q_head_norm is not False
    ):
        raise ValueError(
            "requires eight local attention sinks, complex64 RoPE and unnormalized Q heads"
        )
    gate, bias = m.gate.weight, m.gate.e_score_correction_bias
    if gate.shape != (384, 5120) or gate.dtype != torch.bfloat16 or bias is None:
        raise ValueError("unsupported V4.1 Flash router")
    index_weights = None
    if a.indexer is not None:
        ix = a.indexer
        iw, iws = _matrix(ix.wq_b.weight, _scale(ix.wq_b), 4096, 1280)
        head_weights = ix.weights_proj.weight
        if head_weights.shape != (32, 5120) or head_weights.dtype != torch.bfloat16:
            raise ValueError("expected replicated BF16 index head weights [32, 5120]")
        index_weights = (iw, iws, head_weights.contiguous())
    return SimpleNamespace(
        module=layer,
        a=a,
        front=(qa, qs, wb, wbs, a.q_norm.weight, a.kv_norm.weight),
        output=(oa, oas, ob, obs),
        freq=torch.view_as_real(a.freqs_cis).contiguous(),
        sink=sink.float().contiguous(),
        experts=torch.tensor(table, dtype=torch.int64, device=gate.device),
        gate=gate,
        bias=bias.float().contiguous(),
        keep=keep,
        index_weights=index_weights,
        index=a.indexer is not None or a.compressor is not None,
    )


def _index(layer, backend, x, qr, pos, fb, fused_query):
    from sglang.kernels.ops.attention.dsv4.fp4_indexer_rope_hcu import (
        index_q_rope_pack_weights_hcu,
    )
    from sglang.kernels.ops.attention.dsv4.topk import topk_transform_paged
    from sglang.srt.layers.attention.dsv4.low_ratio_backend_hip import (
        low_ratio_decode_rows_are_identity,
        low_ratio_decode_rows_fit_candidate_span,
    )

    a = layer.a
    rows = x.shape[0]
    if a.compressor is not None:
        backend.forward_low_ratio_sources(
            layer=a,
            x=x,
            q_lora=None,
            positions=pos,
            forward_batch=fb,
            run_indexer=False,
        )
    ix = a.indexer
    if ix is None:
        return
    fm = backend.forward_metadata
    ratio = a.compress_ratio
    core = fm.core_metadata
    meta = fm.c1_indexer_metadata if ratio == 1 else fm.c2_indexer_metadata
    pages, raw = core.sparse_page_indices(ratio), core.sparse_raw_indices(ratio)
    lens, table, block_size = (
        meta.compressed_seq_lens,
        meta.page_table,
        meta.compressed_page_size,
    )
    if getattr(
        backend, "low_ratio_identity_skip", False
    ) and low_ratio_decode_rows_are_identity(backend, fb, ratio):
        topk_transform_paged(
            x.new_empty((rows, 1), dtype=torch.float32),
            lens,
            table,
            pages,
            block_size,
            raw,
        )
        return
    if fused_query is None:
        query, _ = ix.wq_b(qr)
        query, scales, weights = index_q_rope_pack_weights_hcu(
            query.view(rows, 32, 128),
            a.freqs_cis,
            pos,
            ix.head_weights_raw(x),
            ix.head_weight_scale,
            ix.rope_head_dim,
        )
    else:
        query, scales, weights = fused_query
    cache = backend.token_to_kv_pool.get_index_k_with_scale_buffer(a.layer_id)
    if hasattr(backend, "low_ratio_candidate_span"):
        all_fit = low_ratio_decode_rows_fit_candidate_span(backend, fb)
    else:
        lengths = fb.seq_lens_cpu
        all_fit = (
            lengths is not None
            and len(lengths) == rows
            and max(lengths) <= ix.candidate_topk_blocks * ix.candidate_block_size
        )
    use_candidates = (ix.is_candidate_source or ix.uses_candidates) and not all_fit
    max_len = meta.max_compressed_seq_len
    if use_candidates and ix.uses_candidates:
        cand = fm.candidate_metadata
        lens, table = cand.valid_lens, cand.phys_blocks
        max_len, block_size = (
            table.size(1) * ix.candidate_block_size,
            ix.candidate_block_size,
        )
    logits = k2i.scores(
        (query.view(rows, 32, 64), scales),
        cache,
        weights,
        lens,
        table,
        max_len,
        block_size,
    )
    topk_transform_paged(logits, lens, table, pages, block_size, raw)
    if use_candidates and ix.is_candidate_source:
        fm.candidate_metadata = backend.candidate_indexer._block_table(
            logits, lens, meta
        )


def _ptrs(*ts):
    return tuple(t.data_ptr() for t in ts)


class Built(_Built):
    def __init__(self, model, layers, rank, group):
        super().__init__(model, self, layers)
        self.rank = rank
        self.generation = 0
        device = torch.device("cuda", torch.cuda.current_device())
        self.peers = PeerBuffer(MAX_BATCH * collective.NBYTES, group, rank, 8, device)

        def empty(shape, dtype=torch.bfloat16):
            return torch.empty(shape, device=device, dtype=dtype)

        self.first = torch.tensor([1.0, 0.0, 0.0, 0.0], device=device).repeat(
            MAX_BATCH, 1
        )
        self.zero = torch.zeros(MAX_BATCH, device=device, dtype=torch.int32)
        self.keys = empty((MAX_BATCH, 640), torch.int32)
        self.length = empty(MAX_BATCH, torch.int32)
        self.res1, self.res2 = empty((MAX_BATCH, 4, 5120)), empty((MAX_BATCH, 4, 5120))
        self.ac, self.fc = (
            empty(MAX_BATCH * 24, torch.float32),
            empty(MAX_BATCH * 24, torch.float32),
        )
        self.x, self.qr, self.q = (
            empty((MAX_BATCH, 5120)),
            empty((MAX_BATCH, 1280)),
            empty((MAX_BATCH, 8, 512)),
        )
        self.out = empty((MAX_BATCH, 5120))
        self.scratch = empty((MAX_BATCH, SCRATCH_BYTES), torch.uint8)
        self.iq = empty((MAX_BATCH, 32, 64), torch.int8)
        self.iqs = empty((MAX_BATCH, 32), torch.int32)
        self.iw = empty((MAX_BATCH, 32), torch.float32)
        for layer in layers.values():
            if layer.index_weights is not None:
                layer.iq_ptrs = torch.tensor(
                    _ptrs(*layer.index_weights, self.iq, self.iqs, self.iw),
                    device=device,
                    dtype=torch.int64,
                )
        self._normal_moe = None

    @staticmethod
    def tok_par(rows):
        return False

    def _engram_rows(self, hash_ids):
        # DAS owns the host-table lookup and its per-rank distribution.
        return {}

    def _engram(
        self, i, engram, pending, hash_ids, engram_rows, input_ids, forward_batch
    ):
        x, residual, post, comb = pending
        if x is not None:
            residual = self.model.layers[i - 1].hc_post(x, residual, post, comb)
        return engram(residual, hash_ids[:, engram.layer_hash_index], forward_batch)

    def _layer(
        self, L, plan, positions, forward_batch, pending_post, prev_pre, defer_post
    ):
        from sglang.srt.model_executor.forward_context import (
            get_attn_backend,
            get_token_to_kv_pool,
        )

        backend, pool = get_attn_backend(), get_token_to_kv_pool()
        m, a = L.module, L.a
        x, res, post, comb = pending_post
        res = res.contiguous()
        rows = res.shape[0]
        fuse_iq = rows > 4 and L.index_weights is not None
        if "hcu_positions" not in plan.state:
            plan.state["hcu_positions"] = (
                positions.long().contiguous(),
                backend.get_swa_out_cache_loc(forward_batch).int().contiguous(),
            )
        pos, slot = plan.state["hcu_positions"]
        sw = pool.get_swa_raw_buffer(a.layer_id)
        page = pool.get_swa_key_page_size()
        if pool.get_swa_key_layout().value != "v4" or (
            a.compress_ratio and pool.get_extra_key_layout(a.layer_id).value != "v4"
        ):
            raise ValueError("gfx938 K1 and K2 require the V4 paged KV layout")
        ext = sw if not a.compress_ratio else pool.get_extra_key_buffer(a.layer_id)
        ext_page = (
            page if not a.compress_ratio else pool.get_extra_key_page_size(a.layer_id)
        )
        md = backend.forward_metadata.core_metadata
        top = (
            (
                md.sparse_page_indices(a.compress_ratio),
                md.sparse_topk_lengths(a.compress_ratio),
            )
            if a.compress_ratio
            else (self.zero, self.zero)
        )
        idx = (md.swa_page_indices, md.swa_topk_lengths, *top)
        if (
            any(t.dtype != torch.int32 for t in idx)
            or idx[0].stride(-1) != 1
            or top[0].stride(-1) != 1
            or not idx[1].is_contiguous()
            or not top[1].is_contiguous()
        ):
            raise ValueError(
                "expected contiguous int32 indices within each attention row"
            )
        stream = torch.cuda.current_stream()
        k1.launch_k1(
            res.data_ptr(),
            0 if x is None else x.data_ptr(),
            (self.first if prev_pre is None else prev_pre).data_ptr(),
            0 if post is None else post.data_ptr(),
            0 if comb is None else comb.data_ptr(),
            *_ptrs(
                m.hc_attn_fn,
                m.hc_attn_scale,
                m.hc_attn_base,
                m.input_layernorm.weight,
                *L.front,
                L.freq,
                pos,
                slot,
                sw,
                self.res1,
                self.ac,
                self.x,
                self.qr,
                self.q,
                self.scratch,
            ),
            page,
            sw.stride(0) * sw.element_size(),
            x is not None,
            *_ptrs(*idx, self.keys, self.length),
            not L.index,
            stream,
            rows,
            idx[0].stride(0),
            top[0].stride(0),
            L.iq_ptrs.data_ptr() if fuse_iq else 0,
            fuse_iq,
        )
        if L.index:
            query = (
                (self.iq[:rows], self.iqs[:rows], self.iw[:rows]) if fuse_iq else None
            )
            _index(L, backend, self.x[:rows], self.qr[:rows], pos, forward_batch, query)
        self.generation += 1
        k2.launch_k2(
            *_ptrs(self.q, sw, ext, self.keys, self.length),
            page,
            sw.stride(0) * sw.element_size(),
            ext_page,
            ext.stride(0) * ext.element_size(),
            *_ptrs(L.sink, L.freq, pos),
            a.softmax_scale,
            *_ptrs(
                *L.output,
                self.res1,
                self.ac,
                m.hc_ffn_fn,
                m.hc_ffn_scale,
                m.hc_ffn_base,
                m.post_attention_layernorm.weight,
                L.gate,
                L.bias,
                L.experts,
                self.peers.addresses,
            ),
            self.rank,
            8,
            self.generation,
            *_ptrs(self.res2, self.fc, self.out, self.scratch, *idx, slot),
            L.index,
            stream,
            rows,
            idx[0].stride(0),
            top[0].stride(0),
        )
        return _boundary_out(
            m,
            defer_post,
            self.out[:rows],
            self.res2[:rows],
            self.fc[4 * rows : 8 * rows].view(rows, 4),
            self.fc[8 * rows : 24 * rows].view(rows, 4, 4),
            self.fc[: 4 * rows].view(rows, 4),
        )


def _build(model, hf_config, ctx):
    from sglang.srt.distributed import get_tp_group

    group = get_tp_group()
    layers = {
        i: _weights(model.model.layers[i], group.rank_in_group)
        for i in range(model.model.start_layer, model.model.end_layer)
    }
    return Built(model, layers, group.rank_in_group, group.cpu_group)


def _config_reasons(cfg, hf_config):
    from sglang.srt.model_executor.cuda_graph_config import Backend

    reasons = []
    if cfg.disaggregation_mode not in (None, "null") and (
        cfg.disaggregation_mode != "decode"
        or cfg.disaggregation_transfer_backend != "fake"
    ):
        reasons.append(
            "gfx938 supports disaggregation only for fake-prefill decode benchmarks"
        )
    if cfg.cuda_graph_config.decode.backend != Backend.DISABLED:
        reasons.append(
            "gfx938 peer generations require eager decode; use --disable-cuda-graph"
        )
    return reasons


def _model_reasons(model, hf_config, copies):
    a = model.model.layers[0].self_attn
    config = model.model.config
    reasons = [
        f"{key} must be {expected!r}, got {getattr(config, key, None)!r}"
        for key, expected in HF_CONFIG.items()
        if getattr(config, key, None) != expected
    ]
    if a.n_local_heads != 8 or model.model.end_layer - model.model.start_layer != 40:
        reasons.append("requires the 40-layer Flash model with eight local heads")
    return reasons


SPEC = MonoSpec(
    name="deepseek_v41_gfx938_flydsl",
    devices={"gfx938": DeviceLimits(tuple(range(1, MAX_BATCH + 1)), (8,), MAX_BATCH)},
    features=frozenset({Feature.PD_DISAGGREGATION}),
    requires=Requirements(
        dtypes=frozenset({"bfloat16"}),
        hf_config={"model_type": "deepseek_v41"},
        server_args={
            "dp_size": frozenset({1}),
            "ep_size": frozenset({1}),
            "speculative_algorithm": frozenset({None}),
        },
    ),
    numerics=Numerics(
        NumericsKind.TOLERANCE,
        {"k1.q.rel": 5e-3, "k2.ffn.rel": 0.015, "k2i.logits.rel": 1e-5},
    ),
    config_disable_reasons=_config_reasons,
    model_disable_reasons=_model_reasons,
    build=_build,
    api_version=1,
)
