"""Training-time attention fast paths, enabled by train/main.py --fast (off otherwise).

The vision tower runs all images of a batch in one FlashAttention-4 variable-length call. The hybrid attention of the
LLM gives every real token causal attention over its own sample (variable length, no padding) and then recomputes the
<|mask|> rows without a mask over their sample's tokens, the same function as the dense hybrid mask. Without
flash-attn-4 the PyTorch kernels are used.
"""
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers.integrations.sdpa_attention import repeat_kv, sdpa_attention_forward
from transformers.modeling_utils import AttentionInterface

try:
    from flash_attn.cute import flash_attn_varlen_func as _fa4_varlen
except Exception:  # noqa: BLE001
    _fa4_varlen = None

_enabled = False


def fa4_available():
    return _enabled and _fa4_varlen is not None


def _fa4(q, k, v, cu_q, cu_k, max_q, max_k, scale, causal):
    out = _fa4_varlen(q, k, v, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k, max_seqlen_q=max_q, max_seqlen_k=max_k,
                      softmax_scale=scale, causal=causal)
    return out[0] if isinstance(out, tuple) else out


def vision_varlen(q, k, v, cu_seqlens, max_len, scale):
    """q/k/v: [total_patches, heads, head_dim] for all images of the batch -> same shape."""
    return _fa4(q.contiguous(), k.contiguous(), v.contiguous(), cu_seqlens, cu_seqlens, max_len, max_len,
                scale, causal=False)


def _hybrid_fa4(module, query, key, value, scaling, a):
    B, H, L, D = query.shape
    hk = key.shape[1]
    q = query.transpose(1, 2).reshape(B * L, H, D).index_select(0, a['tok_index'])
    k = key.transpose(1, 2).reshape(B * L, hk, D).index_select(0, a['tok_index'])
    v = value.transpose(1, 2).reshape(B * L, hk, D).index_select(0, a['tok_index'])
    o = _fa4(q, k, v, a['cu'], a['cu'], a['max_len'], a['max_len'], scaling, causal=True)
    if a['blk_max_q'] > 0:
        kb, vb = k.index_select(0, a['blk_k']), v.index_select(0, a['blk_k'])
        ob = _fa4(q.index_select(0, a['blk_q']), kb, vb, a['blk_cu_q'], a['blk_cu_k'],
                  a['blk_max_q'], a['blk_max_k'], scaling, causal=False)
        o = o.index_copy(0, a['blk_q'], ob)
    out = query.new_zeros(B * L, H, D).index_copy(0, a['tok_index'], o)
    return out.view(B, L, H, D), None


def _hybrid_sdpa(module, query, key, value, scaling, blocks):
    groups = getattr(module, 'num_key_value_groups', 1)
    key, value = repeat_kv(key, groups), repeat_kv(value, groups)
    with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
        out = F.scaled_dot_product_attention(query, key, value, is_causal=True, scale=scaling)
        if blocks:
            out = out.clone()   # the causal output is saved for backward; write the mask rows into a copy
            for b, s, e, n in blocks:
                out[b:b + 1, :, s:e] = F.scaled_dot_product_attention(
                    query[b:b + 1, :, s:e], key[b:b + 1, :, :n], value[b:b + 1, :, :n], scale=scaling)
    return out.transpose(1, 2).contiguous(), None


def hybrid_attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, is_causal=None,
                     hybrid_attn=None, **kwargs):
    """Registered as 'sdpa' by enable(); without hybrid_attn it is the stock SDPA path."""
    if hybrid_attn is None:
        return sdpa_attention_forward(module, query, key, value, attention_mask, dropout=dropout,
                                      scaling=scaling, is_causal=is_causal, **kwargs)
    if _fa4_varlen is not None:
        return _hybrid_fa4(module, query, key, value, scaling, hybrid_attn)
    return _hybrid_sdpa(module, query, key, value, scaling, hybrid_attn['blocks'])


def enable():
    global _enabled
    AttentionInterface.register('sdpa', hybrid_attention)
    _enabled = True
    print(f'[fast_attention] enabled, FA4 {"available" if _fa4_varlen is not None else "missing -> torch flash"}')
