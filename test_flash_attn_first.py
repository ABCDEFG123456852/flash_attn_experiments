import time
import torch
import torch.nn.functional as F
from flash_attn import flash_attn_func

device = "cuda"
dtype = torch.float16

# 把规模拉大一点，这样差距更明显
B, H, N, D = 4, 16, 2048, 16   # 你之后可以自己再改
Q = torch.randn(B, N, H, D, device=device, dtype=dtype)
K = torch.randn(B, N, H, D, device=device, dtype=dtype)
V = torch.randn(B, N, H, D, device=device, dtype=dtype)

def bench(fn, *args, iters=30):
    # 预热
    for _ in range(10):
        fn(*args)
    torch.cuda.synchronize()

    t0 = time.time()
    for _ in range(iters):
        fn(*args)
    torch.cuda.synchronize()
    t1 = time.time()
    return (t1 - t0) / iters

# -------- baseline: 纯 math kernel（禁用 flash 内核） --------
def naive_attn(q, k, v):
    q_ = q.transpose(1, 2)   # (B, H, N, D)
    k_ = k.transpose(1, 2)
    v_ = v.transpose(1, 2)
    with torch.backends.cuda.sdp_kernel(
        enable_flash=False,
        enable_mem_efficient=False,
        enable_math=True,
    ):
        out = F.scaled_dot_product_attention(
            q_, k_, v_, attn_mask=None, dropout_p=0.0, is_causal=False
        )
    return out.transpose(1, 2)  # (B, N, H, D)

# -------- FlashAttention 扩展 --------
def fa_attn(q, k, v):
    return flash_attn_func(q, k, v, dropout_p=0.0, causal=False)

# -------- correctness check --------
with torch.no_grad():
    out_naive = naive_attn(Q, K, V)
    out_fa = fa_attn(Q, K, V)
    max_diff = (out_naive - out_fa).abs().max().item()
    print("max |naive - flash| =", max_diff)

t_naive = bench(naive_attn, Q, K, V)
t_fa    = bench(fa_attn,    Q, K, V)

print(f"naive (math) : {t_naive*1000:.3f} ms / iter")
print(f"flash-attn   : {t_fa*1000:.3f} ms / iter")
print("speedup:", t_naive / t_fa)
