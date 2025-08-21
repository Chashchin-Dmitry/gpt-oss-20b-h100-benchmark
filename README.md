# GPT-OSS 20B H100 Benchmark

🚀 High-performance load testing suite for GPT-OSS 20B model on NVIDIA H100 GPUs using vLLM inference engine. Measures throughput, latency, memory utilization, and scaling characteristics under various load patterns.

## Features

- **Concurrent load testing** with configurable concurrency levels
- **Detailed latency metrics** (P50, P90, P95, P99)
- **Token throughput measurement** (generation and total tokens/sec)
- **CSV and JSON output** for further analysis
- **Automatic warmup** and health checks
- **Custom prompts** support via external files

## Requirements

```bash
pip install requests numpy pandas
```

## Quick Start

### Basic Usage

```bash
python3 vllm_gptoss20b_benchmark.py \
  --url http://0.0.0.0:8000 \
  --model openai/gpt-oss-20b \
  --n-requests 100 \
  --concurrency 16
```

### Advanced Configuration

```bash
python3 vllm_gptoss20b_benchmark.py \
  --url http://your-vllm-server:8000 \
  --model openai/gpt-oss-20b \
  --n-requests 1000 \
  --concurrency 64 \
  --max-tokens 3000 \
  --temperature 0.7 \
  --top-p 0.95 \
  --timeout 900 \
  --user-file custom_prompt.txt \
  --out-prefix production_test
```

## Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--url` | `http://0.0.0.0:8000` | vLLM server endpoint |
| `--model` | `openai/gpt-oss-20b` | Model name/path |
| `--n-requests` | `1000` | Total number of requests to send |
| `--concurrency` | `64` | Number of concurrent requests per wave |
| `--max-tokens` | `2500` | Maximum tokens to generate |
| `--temperature` | `0.0` | Sampling temperature |
| `--top-p` | `1.0` | Nucleus sampling parameter |
| `--presence-penalty` | `0.0` | Presence penalty for repetition |
| `--timeout` | `900` | Request timeout in seconds |
| `--user-file` | `user_input.txt` | Path to custom user prompt file |
| `--out-prefix` | `nreq` | Prefix for output files |
| `--no-healthcheck` | Flag | Skip health check before starting |
| `--no-warmup` | Flag | Skip warmup phase |
| `--stop-on-error` | Flag | Stop benchmark on first error |

## Output Files

The script generates two output files with timestamps:

1. **CSV Results** (`{prefix}-results-{timestamp}.csv`)
   - Detailed per-request metrics
   - Latency, token counts, success/failure status
   - Error messages if any

2. **JSON Summary** (`{prefix}-summary-{timestamp}.json`)
   - Aggregate statistics
   - Latency percentiles
   - Token throughput (tokens/sec)
   - Success/failure counts

## Example Output

```json
{
  "target_requests": 1000,
  "completed": 1000,
  "failed": 0,
  "waves_run": 16,
  "wall_time_sec": 245.67,
  "p50_latency_sec": 3.45,
  "p90_latency_sec": 5.23,
  "p95_latency_sec": 6.12,
  "p99_latency_sec": 8.34,
  "sum_completion_tokens": 1500000,
  "sum_prompt_tokens": 800000,
  "tps_wall_gen": 6109.34,
  "tps_wall_total": 9367.12
}
```

## Custom Prompts

Create a custom prompt file (e.g., `custom_prompt.txt`) with your JSON data:

```json
{
  "dataset_version": "2.0",
  "analysis_type": "your_analysis",
  "data": {
    "your": "data",
    "goes": "here"
  }
}
```

Then use it:

```bash
python3 vllm_gptoss20b_benchmark.py --user-file custom_prompt.txt
```

## Benchmarking Scenarios

### 1. Latency Testing (Low Concurrency)
```bash
python3 vllm_gptoss20b_benchmark.py \
  --n-requests 100 \
  --concurrency 1 \
  --max-tokens 1000
```

### 2. Throughput Testing (High Concurrency)
```bash
python3 vllm_gptoss20b_benchmark.py \
  --n-requests 5000 \
  --concurrency 128 \
  --max-tokens 500
```

### 3. Stress Testing (Maximum Load)
```bash
python3 vllm_gptoss20b_benchmark.py \
  --n-requests 10000 \
  --concurrency 256 \
  --max-tokens 2000 \
  --timeout 1200
```

### 4. Long Generation Testing
```bash
python3 vllm_gptoss20b_benchmark.py \
  --n-requests 500 \
  --concurrency 32 \
  --max-tokens 4096 \
  --timeout 1800
```

## vLLM Server Setup

Make sure your vLLM server is running:

```bash
# Example vLLM server launch
python -m vllm.entrypoints.openai.api_server \
  --model huggingface/gpt-oss-20b \
  --tensor-parallel-size 4 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.95 \
  --port 8000
```

## Performance Tuning Tips

1. **Warmup is important** - Don't skip warmup for accurate results
2. **Start with lower concurrency** - Gradually increase to find optimal level
3. **Monitor GPU memory** - Use `nvidia-smi` to watch GPU utilization
4. **Network latency** - Run benchmark from same network/region as vLLM server
5. **Token limits** - Adjust `--max-tokens` based on your use case

## Interpreting Results

- **P50 Latency**: Median response time - typical user experience
- **P95/P99 Latency**: Tail latencies - worst-case scenarios
- **TPS (Tokens/sec)**: 
  - `tps_wall_gen`: Generation tokens per second
  - `tps_wall_total`: Total tokens (prompt + generation) per second
- **Wave timing**: Each wave sends `--concurrency` requests in parallel

## Troubleshooting

### Server not responding
```bash
# Check health endpoint manually
curl http://your-server:8000/health
```

### High failure rate
- Reduce `--concurrency`
- Increase `--timeout`
- Check server logs for OOM errors

### Inconsistent results
- Ensure no other workloads on GPU
- Use `--no-warmup` flag carefully
- Run multiple times and average results

## Contributing

Feel free to open issues or submit PRs for improvements!
