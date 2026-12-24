"""Stage 4 -- Fused attention via F.scaled_dot_product_attention (SDPA).

Bottleneck fixed: our hand-written attention launches ~5 separate ops (matmul,
scale, masked_fill, softmax, matmul), each one writing a full [B, H, T, S] score
matrix to memory and reading it back. Why it works: SDPA is one fused kernel
(FlashAttention / memory-efficient attention on GPU, a fused flash-style kernel on
CPU) that computes softmax(QK^T)V tile by tile without materializing the score
matrix, so memory traffic drops from O(T*S) to O(T + S) per head.
Trade-off: almost none -- but you give up easy access to the attention weights,
and the kernel PyTorch picks depends on device, dtype and mask (a dense boolean
mask, as we use for padding, can rule out the fastest flash kernel on GPU).
Speedups are largest for long prompts; for GPT-2 decode at short lengths the win is
small because the matmuls with the weights dominate.
"""
import functools
import torch.nn.functional as F
import common

s3 = common.load_stage(3)


def attention(q, k, v, mask):
    # mask: [B, 1, T, S] bool, True = may attend. Same semantics as stage 3.
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)


def load():
    return common.load_model()


# Everything else (batching, padding, KV cache) is exactly stage 3.
generate = functools.partial(s3.generate, attn=attention)

if __name__ == "__main__":
    import sys
    common.main(sys.modules[__name__])
