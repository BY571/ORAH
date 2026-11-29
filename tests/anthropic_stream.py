"""A finished Anthropic message as the server-sent events of a streamed reply."""

import json

import httpx2


def _event(kind: str, data: dict) -> str:
    return f"event: {kind}\ndata: {json.dumps(dict(data, type=kind))}\n\n"


def stream_events(message: dict) -> str:
    usage = message.get("usage") or {"input_tokens": 0, "output_tokens": 0}
    start = dict(message, content=[], stop_reason=None, stop_sequence=None,
                 usage=dict(usage, output_tokens=0))
    out = [_event("message_start", {"message": start})]
    for i, block in enumerate(message.get("content", [])):
        kind = block["type"]
        if kind == "text":
            first, delta = dict(block, text=""), {"type": "text_delta", "text": block["text"]}
        elif kind == "thinking":
            first, delta = dict(block, thinking="", signature=""), {"type": "thinking_delta",
                                                                    "thinking": block["thinking"]}
        elif kind == "tool_use":
            first, delta = dict(block, input={}), {"type": "input_json_delta",
                                                   "partial_json": json.dumps(block["input"])}
        else:
            first, delta = block, None
        out.append(_event("content_block_start", {"index": i, "content_block": first}))
        if delta is not None:
            out.append(_event("content_block_delta", {"index": i, "delta": delta}))
        if kind == "thinking" and block.get("signature"):
            out.append(_event("content_block_delta", {"index": i, "delta": {
                "type": "signature_delta", "signature": block["signature"]}}))
        out.append(_event("content_block_stop", {"index": i}))
    out.append(_event("message_delta", {
        "delta": {"stop_reason": message.get("stop_reason"), "stop_sequence": None,
                  **({"stop_details": message["stop_details"]} if message.get("stop_details") else {})},
        "usage": {"output_tokens": usage.get("output_tokens", 0)}}))
    out.append(_event("message_stop", {}))
    return "".join(out)


def stream_response(message: dict, status: int = 200) -> httpx2.Response:
    if status != 200:
        return httpx2.Response(status, json=message)
    return httpx2.Response(200, content=stream_events(message).encode(),
                           headers={"content-type": "text/event-stream"})
