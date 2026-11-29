```
Requests: 80
Max new tokens: 100
vLLM version: 0.32.0

Running warmup...
(EngineCore pid=5697) WARNING 11-01 10:55:38 [jit_monitor.py:140] Triton kernel JIT compilation during inference: kernel_unified_attention. This causes a latency spike; consider extending warmup to cover this shape/config.
Warmup completed.

Starting vLLM benchmark...
Rendering prompts: 100% 80/80 [00:00<00:00, 1025.56it/s]Processed prompts: 100%|██████████| 80/80 [00:01<00:00, 41.22it/s, est. speed input: 503.34 toks/s, output: 4125.68 toks/s]
=======================================================
             vLLM BENCHMARK RESULTS
=======================================================
Requests:             80
Prompt tokens:        976
Generated tokens:     8000
Total tokens:         8976

Total time:           2.0314 s
Overall throughput:   4418.60 tok/s
Decode throughput:    3938.15 tok/s

Generation token counts:
Average:              100.00
Minimum:              100
Maximum:              100

Results saved to:
/content/vllm_benchmark_results.json
=======================================================
```