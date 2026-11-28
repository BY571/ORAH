# Ollama

Status: untested.

Ollama serves the OpenAI API at `http://localhost:11434/v1`. Pick a model whose page on ollama.com carries both the `vision` and `tools` tags, for example `mistral-small3.2`. Ollama's default context is small, so raise it:

```bash
OLLAMA_CONTEXT_LENGTH=65536 ollama serve
ollama pull mistral-small3.2
```

```yaml
agents:
  ollama:
    kind: local
    provider: openai_compat
    endpoint: http://localhost:11434/v1
    model: mistral-small3.2
```

Check with `orah model check ollama`.
