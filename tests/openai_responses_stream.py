"""A finished OpenAI Responses API response as the server-sent events of a streamed reply."""

import json

import httpx2


def _event(kind: str, data: dict, seq: list[int]) -> str:
    seq[0] += 1
    return f"event: {kind}\ndata: {json.dumps(dict(data, type=kind, sequence_number=seq[0]))}\n\n"


def stream_events(output: list[dict], usage: tuple[int, int] = (10, 5)) -> str:
    seq = [0]
    base = {"id": "resp_1", "object": "response", "created_at": 0, "model": "gpt-test",
            "status": "in_progress", "output": [], "parallel_tool_calls": True,
            "tool_choice": "auto", "tools": []}
    out = [_event("response.created", {"response": base}, seq)]
    for i, item in enumerate(output):
        empty = dict(item)
        if item["type"] == "message":
            empty["content"] = []
        elif item["type"] == "reasoning":
            empty["summary"] = []
        elif item["type"] == "function_call":
            empty["arguments"] = ""
        out.append(_event("response.output_item.added", {"output_index": i, "item": empty}, seq))
        if item["type"] == "message":
            for j, part in enumerate(item["content"]):
                out.append(_event("response.content_part.added", {
                    "item_id": item["id"], "output_index": i, "content_index": j,
                    "part": dict(part, text="")}, seq))
                out.append(_event("response.output_text.delta", {
                    "item_id": item["id"], "output_index": i, "content_index": j,
                    "delta": part["text"], "logprobs": []}, seq))
                out.append(_event("response.output_text.done", {
                    "item_id": item["id"], "output_index": i, "content_index": j,
                    "text": part["text"], "logprobs": []}, seq))
        elif item["type"] == "reasoning":
            for j, s in enumerate(item["summary"]):
                out.append(_event("response.reasoning_summary_part.added", {
                    "item_id": item["id"], "output_index": i, "summary_index": j,
                    "part": {"type": "summary_text", "text": ""}}, seq))
                out.append(_event("response.reasoning_summary_text.delta", {
                    "item_id": item["id"], "output_index": i, "summary_index": j,
                    "delta": s["text"]}, seq))
        elif item["type"] == "function_call":
            out.append(_event("response.function_call_arguments.delta", {
                "item_id": item["id"], "output_index": i, "delta": item["arguments"]}, seq))
        out.append(_event("response.output_item.done", {"output_index": i, "item": item}, seq))
    done = dict(base, status="completed", output=output, usage={
        "input_tokens": usage[0], "output_tokens": usage[1], "total_tokens": sum(usage),
        "input_tokens_details": {"cached_tokens": 0},
        "output_tokens_details": {"reasoning_tokens": 0}})
    out.append(_event("response.completed", {"response": done}, seq))
    return "".join(out)


def stream_response(output: list[dict], status: int = 200, usage=(10, 5)) -> httpx2.Response:
    if status != 200:
        return httpx2.Response(status, json={"error": {"message": output}})
    return httpx2.Response(200, content=stream_events(output, usage).encode(),
                           headers={"content-type": "text/event-stream"})


def msg(text: str, id_: str = "msg_1") -> dict:
    return {"id": id_, "type": "message", "role": "assistant", "status": "completed",
            "content": [{"type": "output_text", "text": text, "annotations": []}]}


def call(name: str, args: dict, call_id: str = "call_1") -> dict:
    return {"id": "fc_" + call_id, "type": "function_call", "call_id": call_id, "name": name,
            "arguments": json.dumps(args), "status": "completed"}


def reasoning(summary: str) -> dict:
    return {"id": "rs_1", "type": "reasoning", "encrypted_content": "ENC",
            "summary": [{"type": "summary_text", "text": summary}]}
