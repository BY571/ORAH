# vLLM on one 24 GB GPU or several 3090s

Status: untested. If you run it, report what `orah model check` says.

You need a model that does both vision and tool calls and fits your memory, plus room for at least 64k tokens of context. vLLM only returns tool calls with `--enable-auto-tool-choice` and a `--tool-call-parser` that matches the model (`hermes` for Qwen2.5 VL).

## One 24 GB GPU (4090 or 3090)

```bash
pip install vllm
vllm serve Qwen/Qwen2.5-VL-7B-Instruct-AWQ \
  --enable-auto-tool-choice --tool-call-parser hermes \
  --max-model-len 65536 --gpu-memory-utilization 0.92 \
  --host 127.0.0.1 --port 8000
```

If it runs out of memory, try `--max-model-len 32768` (runs then get shorter) or add `--limit-mm-per-prompt '{"image": 8}'`.

## Two or four 3090s

Split a larger model across the cards with `--tensor-parallel-size`:

```bash
vllm serve Qwen/Qwen2.5-VL-32B-Instruct-AWQ \
  --tensor-parallel-size 2 \
  --enable-auto-tool-choice --tool-call-parser hermes \
  --max-model-len 65536 --host 127.0.0.1 --port 8000
```

With four cards, `--tensor-parallel-size 4` fits `Qwen/Qwen2.5-VL-72B-Instruct-AWQ`.

## Config

```yaml
agents:
  vllm:
    kind: local
    provider: openai_compat
    endpoint: http://localhost:8000/v1
    model: Qwen/Qwen2.5-VL-7B-Instruct-AWQ   # the name you passed to vllm serve
```

Bind to `127.0.0.1` (or a private address) unless you also pass `--api-key`; then set `key_env` to a variable holding that key. Check with `orah model check vllm`.
