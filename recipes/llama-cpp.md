# llama.cpp (llama-server)

Status: untested.

`llama-server` needs `--jinja` for tool calls and a projector file (`--mmproj`) for images. With `-hf` it downloads both:

```bash
llama-server -hf ggml-org/Qwen2.5-VL-7B-Instruct-GGUF --jinja -c 65536 -ngl 99 --host 127.0.0.1 --port 8080
# or with local files:
llama-server -m model.gguf --mmproj mmproj.gguf --jinja -c 65536 -ngl 99 --host 127.0.0.1 --port 8080
```

```yaml
agents:
  llama:
    kind: local
    provider: openai_compat
    endpoint: http://localhost:8080/v1
    model: ggml-org/Qwen2.5-VL-7B-Instruct-GGUF   # whatever GET /v1/models lists
```

Check with `orah model check llama`.
