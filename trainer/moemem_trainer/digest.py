"""Memory digest: prompt construction, OpenAI-compatible call, robust parsing.

Implements CONTRACT.md section 3.2.  The model is asked (in Chinese) to return
strict JSON; the parser tolerates Markdown fences and prose around the JSON
object, then drops invalid items and normalises categories.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Mapping, Sequence

from . import net
from .errors import DigestError
from .runtime import Runtime

LOG = logging.getLogger("moemem_trainer")

CATEGORIES: tuple[str, ...] = (
    "人物与关系",
    "偏好与习惯",
    "长期背景与项目",
    "待消化队列",
)
DEFAULT_CATEGORY = "待消化队列"
ACTIONS: tuple[str, ...] = ("add", "update", "discard")

_CATEGORY_ALIASES: dict[str, str] = {
    "人物与关系": "人物与关系",
    "人物关系": "人物与关系",
    "关系": "人物与关系",
    "identity": "人物与关系",
    "relationship": "人物与关系",
    "偏好与习惯": "偏好与习惯",
    "偏好": "偏好与习惯",
    "习惯": "偏好与习惯",
    "preference": "偏好与习惯",
    "preferences": "偏好与习惯",
    "长期背景与项目": "长期背景与项目",
    "长期背景": "长期背景与项目",
    "背景与项目": "长期背景与项目",
    "项目": "长期背景与项目",
    "project": "长期背景与项目",
    "projects": "长期背景与项目",
    "待消化队列": "待消化队列",
    "待消化": "待消化队列",
    "pending": "待消化队列",
}

_FENCE_RE = re.compile(r"```(?:json|JSON)?\s*(.*?)```", re.DOTALL)
MAX_QUERIES = 5
# The local Qwen4 model spends completion budget on hidden reasoning; with
# max_tokens fixed at 2048 that truncated the digest JSON.  Turning reasoning
# off leaves the whole budget for the answer.
DIGEST_REASONING_EFFORT = "off"


def normalize_category(value: Any) -> str:
    """Normalise a category to one of the four allowed values."""

    if not isinstance(value, str):
        return DEFAULT_CATEGORY
    text = value.strip()
    if text in _CATEGORY_ALIASES:
        return _CATEGORY_ALIASES[text]
    lowered = text.lower()
    if lowered in _CATEGORY_ALIASES:
        return _CATEGORY_ALIASES[lowered]
    return DEFAULT_CATEGORY


def _as_bool(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("true", "1", "yes", "y", "是"):
            return True
        if lowered in ("false", "0", "no", "n", "否", ""):
            return False
    return default


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (int, float)):
        return str(value)
    return ""


def _normalize_queries(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    out: list[str] = []
    seen: set[str] = set()
    for raw in value:
        text = _as_text(raw)
        if not text or text in seen:
            continue
        seen.add(text)
        out.append(text)
        if len(out) >= MAX_QUERIES:
            break
    return out


def normalize_item(raw: Any) -> dict[str, Any] | None:
    """Validate/normalise one digest item; return ``None`` if invalid."""

    if not isinstance(raw, dict):
        return None
    action = _as_text(raw.get("action")).lower()
    if action not in ACTIONS:
        return None
    item_id_raw = raw.get("id")
    item_id = _as_text(item_id_raw) if item_id_raw is not None else ""
    summary = _as_text(raw.get("summary"))
    detail = _as_text(raw.get("detail"))
    if action == "add":
        item_id = ""
        if not summary:
            return None
    elif action == "update":
        if not item_id or not summary:
            return None
    else:  # discard
        if not item_id:
            return None
        summary = summary or ""
    category = normalize_category(raw.get("category"))
    queries = _normalize_queries(raw.get("queries"))
    if action == "discard":
        queries = []
    confidence_raw = raw.get("confidence", 0.5)
    try:
        confidence = float(confidence_raw)
    except (TypeError, ValueError):
        confidence = 0.5
    confidence = max(0.0, min(1.0, confidence))
    return {
        "action": action,
        "id": item_id or None,
        "summary": summary,
        "detail": detail,
        "category": category,
        "sensitive": _as_bool(raw.get("sensitive"), False),
        "major_change": _as_bool(raw.get("major_change"), False),
        "queries": queries,
        "confidence": confidence,
    }


def normalize_digest(parsed: Any) -> dict[str, Any]:
    """Normalise a parsed digest JSON object into the result structure."""

    if not isinstance(parsed, dict):
        raise DigestError("digest JSON must be an object")
    raw_items = parsed.get("items")
    if not isinstance(raw_items, list):
        raise DigestError("digest JSON is missing an 'items' list")
    items: list[dict[str, Any]] = []
    dropped = 0
    for raw in raw_items:
        item = normalize_item(raw)
        if item is None:
            dropped += 1
            continue
        items.append(item)
    if dropped:
        LOG.warning("digest: dropped %d invalid item(s)", dropped)
    notes = parsed.get("notes")
    notes_text = notes if isinstance(notes, str) else ("" if notes is None else str(notes))
    return {"items": items, "notes": notes_text}


def extract_json_object(text: str) -> Any:
    """Extract and parse the first ``{`` .. last ``}`` JSON object in ``text``.

    Markdown fences are stripped first; prose before/after the JSON is ignored.
    """

    if not isinstance(text, str) or not text.strip():
        raise DigestError("digest model output is empty")
    candidates: list[str] = []
    for match in _FENCE_RE.finditer(text):
        block = match.group(1).strip()
        if block:
            candidates.append(block)
    candidates.append(text.strip())
    last_error = ""
    for candidate in candidates:
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start == -1 or end == -1 or end <= start:
            continue
        snippet = candidate[start : end + 1]
        try:
            return json.loads(snippet)
        except json.JSONDecodeError as exc:
            last_error = str(exc)
            # A response cut off by max_tokens can still contain complete
            # items before the truncation point.  Keep those instead of
            # failing the whole consolidation.
            salvaged = _salvage_items(candidate)
            if salvaged:
                LOG.warning(
                    "digest: recovered %d item(s) from truncated JSON", len(salvaged)
                )
                return {"items": salvaged, "notes": ""}
    if last_error:
        raise DigestError(
            f"digest model output does not contain valid JSON: {last_error}"
        )
    raise DigestError("digest model output does not contain a JSON object")


def _salvage_items(text: str) -> list[Any]:
    """Return every complete object in the ``items`` array of ``text``.

    Used when the model's JSON is truncated mid-array.  Only fully balanced
    top-level item objects are returned; the incomplete tail is dropped.
    """

    match = re.search(r'"items"\s*:\s*\[', text)
    if not match:
        return []
    items: list[Any] = []
    depth = 0
    start: int | None = None
    in_string = False
    escaped = False
    for index in range(match.end(), len(text)):
        ch = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            if depth == 0:
                start = index
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start is not None:
                    try:
                        items.append(json.loads(text[start : index + 1]))
                    except json.JSONDecodeError:
                        pass
                    start = None
        elif ch == "]" and depth == 0:
            break
    return items


def parse_digest_output(text: str) -> dict[str, Any]:
    """Parse model text into ``{"items": [...], "notes": "..."}``."""

    parsed = extract_json_object(text)
    return normalize_digest(parsed)


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


def build_digest_messages(
    turns: Sequence[Mapping[str, Any]],
    existing_memories: Sequence[Mapping[str, Any]] | None = None,
) -> list[dict[str, str]]:
    """Build the Chinese system/user messages for the digest call."""

    existing = []
    for mem in existing_memories or []:
        if not isinstance(mem, Mapping):
            continue
        history = mem.get("history")
        if not isinstance(history, list):
            history = []
        existing.append(
            {
                "id": _as_text(mem.get("id")),
                "summary": _truncate(_as_text(mem.get("summary")), 300),
                "detail": _truncate(_as_text(mem.get("detail")), 1000),
                "category": _as_text(mem.get("category")),
                "status": _as_text(mem.get("status")),
                "history": [_truncate(_as_text(h), 200) for h in history[-5:]],
            }
        )
    existing_json = json.dumps(existing, ensure_ascii=False, indent=2)
    schema_example = json.dumps(
        {
            "items": [
                {
                    "action": "add | update | discard",
                    "id": "更新/丢弃时的已有记忆 id，否则 null",
                    "summary": "一句话摘要",
                    "detail": "详细事实",
                    "category": "人物与关系 | 偏好与习惯 | 长期背景与项目 | 待消化队列",
                    "sensitive": False,
                    "major_change": False,
                    "queries": ["用户可能提出的问题1", "问题2"],
                    "confidence": 0.9,
                }
            ],
            "notes": "",
        },
        ensure_ascii=False,
        indent=2,
    )
    system = f"""你是一个长期记忆整理助手。请阅读用户与助手的对话，结合已有记忆，按以下规则整理出需要新增、更新或丢弃的记忆条目。

规则：
1. 稳定身份、人际关系、长期偏好与习惯具有最高优先级，应保留并更新。
2. 长期项目、持续进行的学习或工作背景按正常优先级保留。
3. 临时闲聊、一次性寒暄、与用户无关的噪音应丢弃，不要为其创建记忆。
4. 精确数字、时间戳、原文引用不要写入 summary（摘要），应放入 detail 作为外部备注，并把 sensitive 设为 true。
5. 与已有记忆重复的信息应使用 action="update" 并给出已有记忆的 id；已有记忆过时或被否定时使用 action="discard" 并给出其 id；新信息使用 action="add"，id 为 null。
6. 每条记忆给出 1-3 个用户可能提出的问题（queries），用于后续训练检索。
7. category 必须是以下四个值之一：人物与关系、偏好与习惯、长期背景与项目、待消化队列。
8. 若信息导致身份、关系或长期偏好的根本改变，将 major_change 设为 true。
9. 只输出一个 JSON 对象，不要输出任何解释文字或 Markdown 代码块。格式如下：
{schema_example}

已有记忆（JSON 数组，可能为空）：
{existing_json}"""
    turns_json = json.dumps(list(turns), ensure_ascii=False, indent=2)
    user = f"""请整理以下对话记录，只输出 JSON：
{turns_json}"""
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def extract_message_content(response: Mapping[str, Any]) -> str:
    """Extract ``choices[0].message.content`` from a chat completion response."""

    choices = response.get("choices")
    if not isinstance(choices, list) or not choices:
        raise DigestError("digest model response is missing 'choices'")
    choice = choices[0]
    if not isinstance(choice, Mapping):
        raise DigestError("digest model response has an invalid first choice")
    message = choice.get("message")
    content: Any = None
    if isinstance(message, Mapping):
        content = message.get("content")
    if content is None:
        content = choice.get("text")
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, Mapping) and isinstance(part.get("text"), str):
                parts.append(part["text"])
            elif isinstance(part, str):
                parts.append(part)
        content = "".join(parts)
    if not isinstance(content, str) or not content.strip():
        raise DigestError("digest model response has no message content")
    return content


def run_digest(
    runtime: Runtime,
    *,
    api_base: str,
    api_key: str,
    model: str,
    turns: Sequence[Mapping[str, Any]],
    existing_memories: Sequence[Mapping[str, Any]] | None = None,
    timeout: float = 120.0,
) -> dict[str, Any]:
    """Call the digest model and return ``{"items": [...], "notes": "..."}``."""

    messages = build_digest_messages(turns, existing_memories)
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.2,
        "max_tokens": 2048,
        "stream": False,
        "reasoning_effort": DIGEST_REASONING_EFFORT,
    }
    url = net.url_join(api_base, "/v1/chat/completions")
    try:
        resp = runtime.http_request(
            "POST", url, payload, api_key=api_key, timeout=timeout
        )
    except net.HttpConnectionError as exc:
        raise DigestError(f"digest model call failed: {exc}") from exc
    if not resp.ok:
        raise DigestError(
            f"digest model call failed: HTTP {resp.status}: {resp.error_message()}"
        )
    data = resp.json()
    if not isinstance(data, dict):
        raise DigestError("digest model response is not a JSON object")
    content = extract_message_content(data)
    return parse_digest_output(content)
