"""Built-in task presets."""

PRESETS: dict[str, str] = {"baseline": "place the green cube in the grey bin"}


def resolve_task(text_or_name: str) -> str:
    """A preset name gives its task text; anything else is the task text itself."""
    text = (text_or_name or "").strip()
    if not text:
        raise ValueError("the task is empty")
    return PRESETS.get(text, text)
