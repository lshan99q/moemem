"""Qwen4 chat-template loading for local HF checkpoints."""
from __future__ import annotations

from pathlib import Path
from typing import Any


def ensure_chat_template(tokenizer: Any, model_path: str | Path) -> Any:
    """Attach the Qwen4 chat template when the local checkpoint ships none.

    The official Qwen4 HF repo keeps its chat template under
    ``tokenizer-compat/chat_template.jinja``; AutoTokenizer does not pick it up
    automatically, so ``apply_chat_template`` raises and callers fall back to a
    bare user prompt (no system / thinking-off turns), which silently breaks
    parity with Strata's rendered prompts.  Prefer the checkpoint's own file,
    then the copy bundled with the trainer.
    """
    if getattr(tokenizer, "chat_template", None):
        return tokenizer
    root = Path(model_path).expanduser()
    candidates = [
        root / "chat_template.jinja",
        root / "tokenizer-compat" / "chat_template.jinja",
        root / "tokenizer" / "chat_template.jinja",
        Path(__file__).with_name("qwen4_chat_template.jinja"),
    ]
    for path in candidates:
        try:
            if path.is_file():
                text = path.read_text(encoding="utf-8")
                if text.strip():
                    tokenizer.chat_template = text
                    break
        except OSError:
            continue
    return tokenizer
