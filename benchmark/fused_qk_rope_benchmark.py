
import torch

def benchmark_rope_v1(B=32, warmup=100, iterations=1000):

    Q = torch.randn(
        B, 32, 64, device="cuda", dtype=torch.float16
    ).contiguous()

    K = torch.randn(
        B, 4, 64, device="cuda", dtype=torch.float16
    ).contiguous()

    cos_cache, sin_cache = create_rope_cache()

    positions = torch.randint(
        0, MAX_SEQ,
        (B,),
        device="cuda",
        dtype=torch.int64
    )

    for _ in range(warmup):
        rope_v1.fused_rope_(
            Q, K, cos_cache, sin_cache, positions
        )

    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    times = []

    for _ in range(5):

        start.record()

        for _ in range(iterations):
            rope_v1.fused_rope_(
                Q, K, cos_cache, sin_cache, positions
            )

        end.record()
        torch.cuda.synchronize()

        times.append(start.elapsed_time(end) * 1000 / iterations)

    times.sort()

    print("===== ROPE V1 BENCHMARK =====")
    print("GPU:", torch.cuda.get_device_name())
    print("Batch:", B)
    print("Warmup:", warmup)
    print("Iterations per run:", iterations)
    print("Median latency:", times[len(times)//2], "us")
    print("All runs:", times)

benchmark_rope_v1()
