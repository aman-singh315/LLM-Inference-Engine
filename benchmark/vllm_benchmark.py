
import torch
import time
import json
import statistics
import importlib.metadata

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

# ==========================================
# CONFIGURATION
# ==========================================

MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

prompts = [
    "Explain quantum computing.",
    "What is artificial intelligence?",
    "Translate this to French: Hello world.",
    "Summarize World War II.",
    "Explain black holes.",
    "What is reinforcement learning?",
    "Describe climate change.",
    "What is blockchain?",
    "Explain quantum computing in simple terms.",
    "What is artificial intelligence and how does it work?",
    "Explain the difference between machine learning and deep learning.",
    "Translate this sentence to French: Hello, how are you today?",
    "Summarize the major causes of World War II.",
    "Explain how black holes are formed.",
    "What is reinforcement learning? Give a simple example.",
    "Describe the main causes and effects of climate change.",
    "Explain blockchain technology to someone who has never heard of it.",
    "What is the difference between RAM and storage?",
    "Explain how a neural network learns from data.",
    "What are the advantages and disadvantages of electric vehicles?",
    "Explain the concept of recursion using a simple programming example.",
    "What is the purpose of an operating system?",
    "Describe how the internet works from a high level.",
    "Explain the difference between HTTP and HTTPS.",
    "What is a database and why do applications need one?",
    "Explain what an API is and provide a practical example.",
    "What is cloud computing and why is it useful?",
    "Explain the difference between supervised and unsupervised learning.",
    "What are transformers in natural language processing?",
    "Explain how large language models generate text.",
    "What is tokenization in natural language processing?",
    "Why are GPUs useful for training neural networks?",
    "Explain the difference between CPU and GPU architecture.",
    "What is parallel computing and why does it improve performance?",
    "Explain what a cache is in computer architecture.",
     "What is memory fragmentation and why can it be a problem?",
    "Explain virtual memory and how operating systems use it.",
    "What is the difference between a process and a thread?",
    "Explain what a scheduler does in an operating system.",
    "What is dynamic batching in LLM inference?",
    "Explain the difference between prefill and decode in LLM inference.",
    "What is a KV cache and why is it important for LLM inference?",
    "Explain paged attention and why it can reduce KV-cache memory fragmentation.",
    "What is continuous batching and how does it improve inference throughput?",
    "Explain why generating one token at a time can become a bottleneck.",
    "What is quantization and how can it reduce model memory usage?",
    "Explain the difference between FP32, FP16, BF16, and INT8.",
    "Why does matrix multiplication dominate many neural network workloads?",
    "Explain how attention works inside a transformer.",
    "What is multi-head attention and why do transformers use it?",
    "Explain grouped-query attention and how it differs from standard multi-head attention.",
    "What is FlashAttention and what problem does it solve?",
    "Explain why memory bandwidth can become a bottleneck during inference.",
    "What is CUDA and why is it important for GPU computing?",
    "Explain how a CUDA kernel executes work on a GPU.",
    "What is kernel fusion and why can it improve neural network performance?",
    "Explain how inference throughput and latency are different metrics.",
    "What factors should be considered when optimizing an LLM inference engine?",
    "What is quantum computing?",
    "Summarize the theory of relativity.",
    "Why do leaves change color during autumn?",
    "Explain how photosynthesis converts sunlight into energy.",
    "How does the human immune system protect the body?",
    "Explain the difference between weather and climate.",
    "How do earthquakes happen beneath the Earth's surface?",
    "Explain how airplanes generate lift and stay in the air.",
    "Why does the ocean have tides?",
    "Explain how GPS determines the location of a device.",
    "How do solar panels convert sunlight into electricity?",
    "Explain the basic principles behind nuclear energy.",
    "What causes a rainbow to appear after rainfall?",
    "Explain how antibiotics work against bacterial infections.",
    "How does a refrigerator keep food cold?",
    "Explain how satellites communicate with ground stations.",
    "Why do metals conduct electricity better than most materials?",
    "Explain how a compiler converts source code into machine code.",
    "What is garbage collection in programming languages?",
    "Explain the difference between encryption and hashing.",
    "How does a web browser load and display a webpage?",
    "Explain how distributed systems handle failures between servers.",

]

# same max new token value
MAX_NEW_TOKENS = 100

assert len(prompts) > 0, "Add your benchmark prompts first."

print("Requests:", len(prompts))
print("Max new tokens:", MAX_NEW_TOKENS)

# ==========================================
# TOKENIZER
# ==========================================

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# Tokenize individually to preserve the exact prompt token IDs.
prompt_token_ids = [
    tokenizer(
        prompt,
        add_special_tokens=True
    )["input_ids"]
    for prompt in prompts
]

# Passing the token IDs directly to vLLM.
token_prompts = [
    {"prompt_token_ids": ids}
    for ids in prompt_token_ids
]

prompt_token_count = sum(
    len(ids) for ids in prompt_token_ids
)

print("Total prompt tokens:", prompt_token_count)

# ==========================================
# INITIALIZE vLLM
# ==========================================

llm = LLM(
    model=MODEL_NAME,
    dtype="float16",
    gpu_memory_utilization=0.90,
    max_model_len=2048,
    max_num_seqs=max(128, len(prompts)),
    max_num_batched_tokens=8192,
    generation_config="vllm",
    enable_prefix_caching=False,
)

print("vLLM version:", importlib.metadata.version("vllm"))

# ==========================================
# GENERATION PARAMETERS
# ==========================================

sampling_params = SamplingParams(
    temperature=0.0,
    top_p=1.0,
    max_tokens=MAX_NEW_TOKENS,
    ignore_eos=True,
)

# ==========================================
# WARMUP - this is not included in the vllm benchmark
# ==========================================

print("\nRunning warmup...")

warmup_params = SamplingParams(
    temperature=0.0,
    max_tokens=2,
    ignore_eos=True,
)

llm.generate(
    [token_prompts[0]],
    warmup_params,
    use_tqdm=False
)

if torch.cuda.is_available():
    torch.cuda.synchronize()

print("Warmup completed.")

# ==========================================
# BENCHMARK
# ==========================================

print("\nStarting vLLM benchmark...")

if torch.cuda.is_available():
    torch.cuda.synchronize()

start_time = time.perf_counter()

outputs = llm.generate(
    token_prompts,
    sampling_params,
    use_tqdm=True
)

if torch.cuda.is_available():
    torch.cuda.synchronize()

end_time = time.perf_counter()

total_time = end_time - start_time

# ==========================================
# COLLECT METRICS
# ==========================================

generated_token_counts = [
    len(output.outputs[0].token_ids)
    for output in outputs
]

decode_tokens = sum(generated_token_counts)

total_tokens = prompt_token_count + decode_tokens

overall_throughput = total_tokens / total_time
decode_throughput = decode_tokens / total_time

print("\n" + "=" * 55)
print("             vLLM BENCHMARK RESULTS")
print("=" * 55)

print(f"Requests:             {len(prompts)}")
print(f"Prompt tokens:        {prompt_token_count}")
print(f"Generated tokens:     {decode_tokens}")
print(f"Total tokens:         {total_tokens}")

print(f"\nTotal time:           {total_time:.4f} s")
print(f"Overall throughput:   {overall_throughput:.2f} tok/s")
print(f"Decode throughput:    {decode_throughput:.2f} tok/s")

print("\nGeneration token counts:")
print(f"Average:              {statistics.mean(generated_token_counts):.2f}")
print(f"Minimum:              {min(generated_token_counts)}")
print(f"Maximum:              {max(generated_token_counts)}")

# ==========================================
# SAVE RESULTS
# ==========================================

results = {
    "engine": "vLLM",
    "model": MODEL_NAME,
    "dtype": "float16",
    "requests": len(prompts),
    "max_new_tokens": MAX_NEW_TOKENS,
    "prompt_tokens": prompt_token_count,
    "generated_tokens": decode_tokens,
    "total_tokens": total_tokens,
    "total_time_seconds": total_time,
    "overall_throughput_tok_s": overall_throughput,
    "decode_throughput_tok_s": decode_throughput,
    "generated_tokens_per_request": generated_token_counts,
    "vllm_version": importlib.metadata.version("vllm"),
}

with open("/content/vllm_benchmark_results.json", "w") as f:
    json.dump(results, f, indent=4)

print("\nResults saved to:")
print("/content/vllm_benchmark_results.json")
print("=" * 55)
