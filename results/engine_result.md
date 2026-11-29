```
Fused RoPE cache ready: torch.Size([2048, 32]) torch.float16

--- Submitted initial requests ---
Prefill batch size 58 | 0.2274s

--- Injecting MORE requests during decode ---
Prefill batch size 22 | 0.0411s

===== DECODE LATENCY BENCHMARK =====
Decode steps:       104
Average latency:    22.533 ms
P50 latency:        22.300 ms
P90 latency:        23.698 ms
P95 latency:        24.274 ms
Min latency:        20.856 ms
Max latency:        26.298 ms

===== THROUGHPUT =====
Total time:         2.7547 s
Total tokens:       8000
Decode tokens:      7920
Overall throughput: 2904.09 tok/s
Decode throughput:  2875.05 tok/s

===== BATCHING =====
Average requests/step: 75.38
Total loop iterations: 104
No profiling data recorded.
```