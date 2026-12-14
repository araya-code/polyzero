"""Value-only leaf head (D47 (4) leaf; M2 step 8 search): queries (summary + new part + child canvas tokens) attend
to the cached parent states. `forward` is the reference (nn.TransformerDecoder, pre-norm, GELU, no dropout);
`forward_shared` is the D50 leaf-round implementation for the K children of ONE expansion: the parent memory and its
cross-attention keys/values are computed once and shared by the K children (expand() alone shares memory, not
compute). Same weights and the same function: values within 1e-5 of `forward` (tests/test_leaf_head.py)."""
import torch
import torch.nn.functional as F
from torch import nn


class LeafHead(nn.Module):
    def __init__(self, d, heads, layers=2):
        super().__init__()
        layer = nn.TransformerDecoderLayer(d, heads, 4 * d, dropout=0.0, activation="gelu", batch_first=True,
                                           norm_first=True)
        self.dec = nn.TransformerDecoder(layer, layers)
        self.value = nn.Linear(d, 1)
        self.heads = heads

    def forward(self, q, memory, mem_pad):
        return self.value(self.dec(q, memory, memory_key_padding_mask=mem_pad)[:, 0])

    def memory_kv(self, memory):
        """Per layer (k, v) of ONE parent's memory (1, L, d) -> each (1, heads, L, d / heads)."""
        out = []
        for layer in self.dec.layers:
            mha = layer.multihead_attn
            d = mha.embed_dim
            w, b = mha.in_proj_weight, mha.in_proj_bias
            k = F.linear(memory, w[d:2 * d], b[d:2 * d])
            v = F.linear(memory, w[2 * d:], b[2 * d:])
            out.append(tuple(t.view(1, -1, self.heads, d // self.heads).transpose(1, 2) for t in (k, v)))
        return out

    def forward_shared(self, q, kv, mem_pad=None):
        """q (K, Lq, d) of the K children of one expansion; kv = memory_kv(parent memory); mem_pad (1, L) or None."""
        n, lq, d = q.shape
        h, dh = self.heads, d // self.heads
        mask = None
        if mem_pad is not None and bool(mem_pad.any()):
            mask = torch.zeros(1, 1, 1, mem_pad.shape[-1], dtype=q.dtype).masked_fill(mem_pad.view(1, 1, 1, -1),
                                                                                      float("-inf"))
        x = q
        for layer, (k, v) in zip(self.dec.layers, kv):
            y = layer.norm1(x)
            x = x + layer.self_attn(y, y, y, need_weights=False)[0]
            y = layer.norm2(x)
            mha = layer.multihead_attn
            qh = F.linear(y, mha.in_proj_weight[:d], mha.in_proj_bias[:d]).view(n, lq, h, dh).transpose(1, 2)
            att = F.scaled_dot_product_attention(qh, k.expand(n, -1, -1, -1), v.expand(n, -1, -1, -1), attn_mask=mask)
            x = x + mha.out_proj(att.transpose(1, 2).reshape(n, lq, d))
            y = layer.norm3(x)
            x = x + layer.linear2(F.gelu(layer.linear1(y)))
        return self.value(x[:, 0])
