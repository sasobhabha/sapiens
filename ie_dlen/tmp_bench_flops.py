"""Raw matmul + a tiny transformer loop, to separate GPU compute
power from per-op dispatch overhead."""
import time

import torch


def gemm_bench(dev, n, iters):
    a = torch.randn(n, n, device=dev)
    b = torch.randn(n, n, device=dev)
    for _ in range(2):
        c = a @ b
    torch.mps.synchronize()
    t0 = time.time()
    for _ in range(iters):
        c = a @ b
    torch.mps.synchronize()
    dt = time.time() - t0
    tflops = 2.0 * n ** 3 * iters / dt / 1e12
    print("gemm fp32 n={} iters={} {:0.1f}s -> {:.1f} TFLOPS"
          .format(n, iters, dt, tflops))


def model_bench(model, steps):
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    x = torch.randint(0, 256, (4, 320), device="mps")
    mod = model.module if hasattr(model, "module") else model
    for i in range(steps):
        t0 = time.time()
        logits = mod.forward_logits(x)
        loss = torch.nn.functional.cross_entropy(
            logits[:, 1:], x[:, 1:])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        torch.mps.synchronize()
        print("miniblk step {} loss {:.2f} {:.1f}s".format(
            i, loss.item(), time.time() - t0))


if __name__ == "__main__":
    import sys
    dev = torch.device("mps")
    gemm_bench(dev, 4096, 10)
    gemm_bench(dev, 2048, 40)
    nv = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    if nv:
        from ie_dlen.modules.lm_v2 import ByteLLMV2
        m = ByteLLMV2(256).to(dev)
        model_bench(m, 3)
