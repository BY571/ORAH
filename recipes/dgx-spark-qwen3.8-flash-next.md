# One DGX Spark: Qwen3.8 Flash Next (TensorFold)

Status: tested. `orah model check` passed on 2026-11-28 (ORAH 8a7ff66, recipe commit b956dba): models 16 ms, chat 0.5 s, tool call 6.4 s, image 1.1 s, with the config below.

Hardware: one DGX Spark (GB10, 128 GB unified memory) with nothing else large on the GPU. Server: [Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold). It serves tool calls and image input, with a 262k token window. This is the model we use and recommend: MiaAI-Lab's [Qwen3.8-Flash-Next-Single-DGX-Spark](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark) now points to this faster TensorFold recipe.

## Before you start

* About 160 GB free disk (the checkpoint is about 96 GiB, plus the container image).
* About 107 GiB of free memory at start; `start.sh` refuses to launch below that.
* Docker with the NVIDIA container runtime, your user in the `docker` group.
* The first run builds the engine and downloads the checkpoint, so it takes a while. Later starts only load the weights.

## Security

The server listens on `0.0.0.0` by default and has no API key: anyone who can reach port 8888 can use it. Bind it to a private or tailnet address, or to localhost and reach it through an ssh tunnel.

## Start

```bash
git clone https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold.git
cd Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold
HOST=100.x.y.z ./start.sh        # your Spark's tailnet or LAN address
# or: HOST=127.0.0.1 ./start.sh, then on the ORAH machine: ssh -N -L 8888:127.0.0.1:8888 my-spark
```

It prints `Qwen3.8-Flash-Next is now LIVE! on port 8888` when ready. `./stop.sh` stops it.

## Config

```yaml
agents:
  qwen-spark:
    kind: local
    provider: openai_compat
    endpoint: http://my-spark:8888/v1    # or http://127.0.0.1:8888/v1 through the tunnel
    model: Qwen3.8-Flash-Next
    runs_on: my-spark
    max_tokens: 8192                       # room for the thinking and the answer
    extra_body: {thinking_budget: 4096}    # the server ends the thinking after 4096 tokens
    # The model thinks before it answers. To trade thinking for speed, use one of these
    # in place of the extra_body line above:
    # extra_body: {thinking_budget: 4096, chat_template_kwargs: {reasoning_effort: low}}
    # extra_body: {chat_template_kwargs: {enable_thinking: false}}
default_agent: qwen-spark
```

Then `orah model check qwen-spark`.

## Notes

* Why the two active lines: by default the model thinks first, and an unbounded think can run into the request timeout (`timeout_s`, 600 s for a local agent) or use all of `max_tokens` and come back with no answer. `thinking_budget` makes the server close the think block and start the answer. If a turn still comes back empty, ORAH retries it once with thinking off.
* Do not copy the model card's `presence_penalty` into `extra_body`: this server answers HTTP 400 to a nonzero `presence_penalty` or `frequency_penalty`. Steer repetition with `temperature`, `top_p`, `top_k` or `min_p` instead.
* The first request with a new image size can take about 35 s; later requests with the same size are much faster. The image line of `orah model check` may show that delay.
