# Local model recipes

ORAH talks to any server that speaks the OpenAI chat completions API. It never starts, stops or manages that server: you bring one up on your own hardware, point an agent at it, and check it.

For local inference we use and recommend Qwen3.8 Flash Next from MiaAI-Lab: [Qwen3.8-Flash-Next-Single-DGX-Spark](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark). Its recipe for one DGX Spark is [dgx-spark-qwen3.8-flash-next.md](dgx-spark-qwen3.8-flash-next.md).

## What the server must do

1. Serve `POST /v1/chat/completions` and `GET /v1/models` (the OpenAI API).
2. Tool calls: answer with `tool_calls` when the request carries `tools`. Most servers need a flag for this.
3. Image input: accept `image_url` parts with `data:image/png;base64,...` URLs. That means a vision model, and on some servers a projector file.
4. Enough context: about 64k tokens or more. A run carries camera frames and tool results, and it grows.

## Add the agent

Add a block like this under `agents:` in your config (`orah setup` can write it for you: pick `l` at the model step):

```yaml
agents:
  my-local:
    kind: local
    provider: openai_compat
    endpoint: http://localhost:8000/v1   # the server's base URL, ending in /v1
    model: the-model-id                   # as GET /v1/models lists it
    # optional:
    # key_env: MY_SERVER_KEY              # sent as a bearer token when set
    # timeout_s: 600                      # per request (default 600 for local, 120 for api)
    # max_tokens: 8192
    # temperature: 0.2
    # extra_body: {chat_template_kwargs: {enable_thinking: false}}   # merged into every request
default_agent: my-local
```

## Verify

```bash
orah model check my-local
```

It lists the server's models, sends a short chat, round trips a tool call (`add(2, 3)`) and asks what color a red square is. Each line prints ok or FAIL with its latency; the command exits nonzero on any failure. `orah doctor` also checks that the endpoint answers and lists the model.

## Recipes

| Hardware | Model | Server | Status |
| --- | --- | --- | --- |
| One DGX Spark (GB10, 128 GB) | Qwen3.8 Flash Next | TensorFold | being verified: [dgx-spark-qwen3.8-flash-next.md](dgx-spark-qwen3.8-flash-next.md) |
| One 24 GB GPU (4090, 3090), or two to four 3090s | Qwen2.5 VL (AWQ) | vLLM | untested: [vllm.md](vllm.md) |
| A GPU or a Mac with enough memory | Qwen2.5 VL (GGUF) | llama.cpp | untested: [llama-cpp.md](llama-cpp.md) |
| Anything Ollama runs on | a model with vision and tools | Ollama | untested: [ollama.md](ollama.md) |

## Add a recipe

Copy one of the files above and keep it short: the hardware, the model, the commands that start the server, the config block to paste, and the status. Mark it tested only once `orah model check` passes on that hardware, and say which ORAH commit you used. Open a pull request with the new file and a row in the table.
