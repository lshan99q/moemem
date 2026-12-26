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
ACTIONS: tuple[str, ...] = ("add", "update", "reinforce", "consolidate", "discard")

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
MIN_ADD_QUERIES = 3
MAX_ENTITIES = 32
MAX_SOURCE_IDS = 64
DEFAULT_IMPORTANCE = 3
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


def _normalize_importance(value: Any) -> int:
    """Clamp importance to the 1..5 range (default 3)."""

    if isinstance(value, bool):
        return DEFAULT_IMPORTANCE
    try:
        number = int(float(value))
    except (TypeError, ValueError):
        return DEFAULT_IMPORTANCE
    return max(1, min(5, number))


def _normalize_entities(value: Any) -> list[str]:
    """Return unique, trimmed entity labels (array input only)."""

    if not isinstance(value, list):
        return []
    out: list[str] = []
    seen: set[str] = set()
    for raw in value:
        text = _as_text(raw)
        if not text or text in seen:
            continue
        seen.add(text)
        out.append(text[:120])
        if len(out) >= MAX_ENTITIES:
            break
    return out


def _normalize_source_ids(value: Any) -> list[str]:
    """Return unique, non-empty source memory ids for consolidate."""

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
        if len(out) >= MAX_SOURCE_IDS:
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
    source_ids = _normalize_source_ids(raw.get("source_ids"))
    if action == "add":
        item_id = ""
        if not summary:
            return None
    elif action == "update":
        if not item_id or not summary:
            return None
    elif action == "reinforce":
        # Reinforce never rewrites the text; only the id matters.
        if not item_id:
            return None
        summary = ""
        detail = ""
        source_ids = []
    elif action == "consolidate":
        item_id = ""
        if not summary or not source_ids:
            return None
    else:  # discard
        if not item_id:
            return None
        summary = summary or ""
    if action != "consolidate":
        # source_ids only has meaning for consolidate; ignore stray values.
        source_ids = []
    category = normalize_category(raw.get("category"))
    queries = _normalize_queries(raw.get("queries"))
    if action in ("discard", "reinforce"):
        queries = []
    entities = _normalize_entities(raw.get("entities"))
    if action in ("discard", "reinforce"):
        entities = []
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
        "importance": _normalize_importance(raw.get("importance")),
        "entities": entities,
        "source_ids": source_ids,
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
                "importance": _normalize_importance(mem.get("importance")),
                "strength": mem.get("strength", 1.0),
                "mentions": mem.get("mentions", 1),
                "entities": _normalize_entities(mem.get("entities")),
                "consolidated": _as_bool(mem.get("consolidated"), False),
                "source_ids": _normalize_source_ids(
                    mem.get("source_ids", mem.get("sourceIds"))
                ),
            }
        )
    existing_json = json.dumps(existing, ensure_ascii=False, indent=2)
    schema_example = json.dumps(
        {
            "items": [
                {
                    "action": "add | update | reinforce | consolidate | discard",
                    "id": "update/discard/reinforce 时的已有记忆 id，否则 null",
                    "summary": "一句话摘要",
                    "detail": "详细事实",
                    "category": "人物与关系 | 偏好与习惯 | 长期背景与项目 | 待消化队列",
                    "sensitive": False,
                    "major_change": False,
                    "importance": 3,
                    "entities": ["关联实体1", "关联实体2"],
                    "source_ids": [],
                    "queries": ["用户可能提出的问题1", "问题2", "问题3"],
                    "confidence": 0.9,
                }
            ],
            "notes": "",
        },
        ensure_ascii=False,
        indent=2,
    )
    system = f"""你是一个长期记忆整理助手，模拟海马体的睡眠整理。请阅读用户与助手的对话，结合已有记忆，按以下规则整理出需要新增、更新、强化、合并或丢弃的记忆条目。

规则：
1. 稳定身份、人际关系、长期偏好与习惯具有最高优先级，应保留并更新。
2. 长期项目、持续进行的学习或工作背景按正常优先级保留。
3. 临时闲聊、一次性寒暄、与用户无关的噪音应丢弃，不要为其创建记忆。
4. 单向事实信任原则（只信 user，不信 assistant 猜错）：只允许采信 user 角色亲口陈述或明确确认的事实；严禁将 assistant 回忆出错、猜测、幻觉或编造的内容（如猜错的名字、不存在的目录路径、未获用户确认的细节）写入 summary/detail/queries/entities 或覆盖已有记忆。即使 user 说“不对/不完全对”，只要 user 未给出明确的新事实，就保持原记忆不变，绝不把 assistant 的错误答案或“需确认/待核实”写进台账。
5. 正向事实原则（禁止复述干扰词与元注释）：记录或更新用户纠正后的记忆时，只保留纯净的正向正确事实，严禁在 summary/detail/queries/entities 中复述助手曾经说错的错误名字、错误称呼或错误内容（例如不要写“不是老陈”“而非老陈”“曾误记为花卷”），也禁止写入“需核实”“存在合并痕迹”“助手在某对话中提到”等元注释。
6. 过滤元测试与排障对话：纯粹“考你记不记得 / 追问记忆从哪来 / 测试记忆检索或加载一致性 / 排查记忆或引擎 Bug 指令”等元对话，不得新建长期记忆条目（不要创建“测试了记忆检索能力”这类条目）；若对话顺带印证了已有真实记忆，最多对该已有记忆发 reinforce 或直接忽略。
7. 精确数字、时间戳、原文引用不要写入 summary（摘要），应放入 detail 作为外部备注，并把 sensitive 设为 true。
8. 五种动作：
   - add：新信息使用 action="add"，id 为 null。必须给出 importance（1..5 的整数：1=琐事，3=常规长期，5=核心身份/重大事实）、entities（关联实体标签数组）以及 3~5 条不同视角的用户可能提问（queries）。
   - update：与已有记忆相关但有真实演变时使用 action="update" 并给出已有记忆 id；仅对用户真实状态随时间演变保留时间线脉络（例如“以前 A → 现在 B”），不要用于记录助手答错后再纠正。
   - reinforce：新对话再次印证已有记忆、正文不变时使用 action="reinforce"，只回传已有记忆 id（无需 summary/detail），用于强化该记忆。
   - consolidate：多条零碎旧记忆属于同一主题时使用 action="consolidate"，给出 source_ids（被合并的已有记忆 id 数组），summary/detail 写成抽象合并后的高层长期认知，不要堆积流水账；同样给出 importance、entities 与 3~5 条 queries。
   - discard：已有记忆明确失效、错误或被否定时使用 action="discard" 并给出其 id。
9. add/update/consolidate 均给出 3~5 条不同视角的 queries，用于后续训练检索。
10. category 必须是以下四个值之一：人物与关系、偏好与习惯、长期背景与项目、待消化队列。
11. 若信息导致身份、关系或长期偏好的根本改变，将 major_change 设为 true。
12. 只输出一个 JSON 对象，不要输出任何解释文字或 Markdown 代码块。格式如下：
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
        "moemem_context": False,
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
