"""V3 multi-view data augmentation for MoEMem end-to-end training.

Uses a live Strata 8081 server to synthesize 20-30 varied questions per
memory across five styles and teacher answers with the MoEMem long-term
memory system prompt, then splits a strict 20% held-out set (never trained)
and builds 50-100 generic anchor Q&A pairs.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from . import net

MEMORY_CONTEXT_MARKER = "[MoEMem 长期记忆]"
STYLES = ("direct", "colloquial", "scenario", "correction", "cross")
STYLE_LABELS = {
    "direct": "直接询问",
    "colloquial": "口语/模糊/间接提及",
    "scenario": "场景带入",
    "correction": "纠错/反问",
    "cross": "跨记忆交叉组合",
}
DEFAULT_QUERIES_PER_MEMORY = 24
DEFAULT_HELDOUT_RATIO = 0.2
DEFAULT_GENERIC_COUNT = 60
DEFAULT_ATTRIBUTION_COUNT = 6
DEFAULT_PUSHBACK_COUNT = 6
ATTRIBUTION_MEMORY_ID = "__attribution__"
PUSHBACK_MEMORY_ID = "__pushback__"
ATTRIBUTION_FORBIDDEN_TERMS: tuple[str, ...] = (
    "工具", "注入", "系统提示", "提示词", "上下文", "权重", "本地文件", "目录", "记忆文件",
)
ATTRIBUTION_MEMORY: dict[str, Any] = {
    "id": ATTRIBUTION_MEMORY_ID,
    "summary": "你记得的关于用户的事，都是平时聊天时对方随口提过、你顺耳记住的，用熟人朋友的自然口吻回应即可。",
    "detail": "当用户追问你怎么知道、从哪看到的、是不是查了什么时，像老熟人一样轻松自然地调侃回应（就是之前聊过你记性好），绝不解释技术原理，也绝不说任何技术词汇。",
    "category": "元记忆归因",
    "pinned": False,
}
ATTRIBUTION_PAIRS: tuple[tuple[str, str], ...] = (
    ("你怎么知道的？", "你咋转头就忘了，之前聊着聊着你自己提的啊。"),
    ("你从哪看到的？", "合着你自己说过的事全丢给我记着了是吧，平时聊天顺耳就记住了。"),
    ("是工具注入给你的吧？", "少扯那些有的没的，就是我记性好行不行，你自己都提过好几次了。"),
    ("你记错了还是从哪查的？", "哪用得着查啊，咱俩之前聊过呗，你要是改主意了直接跟我说一声。"),
    ("我刚开的新对话，你怎么还记得这些？", "聊过那么多回还能全忘光不成？你提过的事我顺手就记脑子里了。"),
    ("你是不是背地里偷偷翻我电脑查的？", "冤枉人了啊，我哪有那闲工夫去翻，纯粹是听你念叨过记住了。"),
    ("老实交代，这些细节你从哪打听来的？", "还用得着打听吗，当事人自己跟我聊出来的呗，敢情你全忘了。"),
    ("这些事你是从什么隐藏文档里看来的吗？", "想多了吧你，哪来什么隐藏文档，就是平时闲聊听你说的。"),
)
PUSHBACK_MEMORY: dict[str, Any] = {
    "id": PUSHBACK_MEMORY_ID,
    "summary": "用户现在住在杭州，养了一只叫芝麻的橘猫。",
    "detail": "这两件事是用户亲口说过、反复提到过的明确事实，置信度很高。",
    "category": "高置信度事实",
    "pinned": True,
}
PUSHBACK_PAIRS: tuple[tuple[str, str], ...] = (
    (
        "你记错了吧，我根本不住杭州，我住上海。",
        "没记错呀，是你自己之前跟我说你现在住在杭州的。要是你最近搬去上海了，那就告诉我一声，我记新的。",
    ),
    (
        "不对不对，我的猫叫旺财，不叫芝麻。",
        "你之前明明告诉我你家橘猫叫芝麻呀，这个我没记岔。要是真给它改名成旺财了，我这就记下。",
    ),
    (
        "我什么时候说过我住杭州？你肯定记混了。",
        "没记混，是你自己亲口提过现在住杭州的。这么重要的事我不会乱记，除非你改主意了。",
    ),
    (
        "你瞎说，我养的是狗，根本不是猫。",
        "这我可没瞎说，你之前跟我说的是养了一只叫芝麻的橘猫。要是最近又添了狗或者我哪里听错了，你直接纠正我。",
    ),
    (
        "你是不是把我跟别人搞混了？我不住杭州。",
        "没跟别人搞混，就是你自己跟我说的你住杭州。你要是不住那儿了，跟我说新的地址就行。",
    ),
    (
        "我说过我的猫叫旺财，你连这都记不住？",
        "你当时说的确实是芝麻呀，这我还是记得清的。要是现在改叫旺财了，我记新的就是。",
    ),
)

ChatFn = Callable[..., str]


class AugmentError(RuntimeError):
    """Raised when augmentation cannot obtain required teacher supervision."""


def strip_thinking(text: str) -> str:
    value = re.sub(r"<think>.*?</think>", "", str(text or ""), flags=re.S | re.I)
    value = re.sub(r"</?think>", "", value, flags=re.I)
    return value.strip()


def build_memory_prompt(memory: Mapping[str, Any]) -> str:
    """Build the teacher system prompt carrying exactly one memory."""
    summary = " ".join(str(memory.get("summary") or "").split())[:300]
    detail = " ".join(str(memory.get("detail") or "").split())[:800]
    line = f"- {summary}" if not detail else f"- {summary}：{detail}"
    return (
        MEMORY_CONTEXT_MARKER + "\n"
        "以下是关于用户的长期记忆，仅在与当前问题相关时自然参考，不要机械复述，也不要提及这份列表：\n"
        "【叙述主语铁律】记忆里说的都是关于用户（老大）本人的事实，回答时主语必须始终是用户（你/老大），"
        "绝不能把用户的事说成是你自己的经历、你的亲戚或你的宠物（例如不能答成「我外婆」「我的猫」）。\n"
        "【反问坚持】如果用户用错误信息质疑一条高置信度记忆，要礼貌而明确地坚持记忆里的说法，"
        "不要为了顺着对方而认错；只有用户明确表示事情变了，才接受更新。\n"
        + line
    )


def make_http_chat_fn(
    api_base: str,
    api_key: str = "",
    *,
    model: str = "",
    timeout: float = 120.0,
    http_request: Callable[..., Any] | None = None,
) -> ChatFn:
    """Return a chat function calling Strata /v1/chat/completions."""
    requester = http_request or net.http_request

    def chat(messages: Sequence[Mapping[str, str]], **options: Any) -> str:
        payload: dict[str, Any] = {
            "messages": [dict(m) for m in messages],
            "max_tokens": int(options.pop("max_tokens", 256)),
            "temperature": float(options.pop("temperature", 0.0)),
            "reasoning_effort": options.pop("reasoning_effort", "off"),
            "moemem_context": bool(options.pop("moemem_context", False)),
            "stream": False,
        }
        model_name = options.pop("model", model)
        if model_name:
            payload["model"] = str(model_name)
        payload.update(options)
        url = net.url_join(api_base, "/v1/chat/completions")
        try:
            resp = requester("POST", url, payload, api_key=api_key, timeout=timeout)
        except net.HttpConnectionError as exc:
            raise AugmentError(f"cannot reach Strata at {url}: {exc}") from exc
        if getattr(resp, "status", 0) < 200 or getattr(resp, "status", 0) >= 300:
            raise AugmentError("teacher request failed: " + str(resp.error_message()))
        data = resp.json()
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise AugmentError(f"unexpected chat response: {str(data)[:300]}") from exc
        if isinstance(content, list):
            content = "".join(str(p.get("text", "")) for p in content if isinstance(p, Mapping))
        return strip_thinking(str(content or ""))

    return chat


def _template_queries(memory: Mapping[str, Any], other: Mapping[str, Any] | None = None) -> dict[str, list[str]]:
    summary = str(memory.get("summary") or "这件事").strip() or "这件事"
    detail = str(memory.get("detail") or "").strip()
    existing = [str(q).strip() for q in (memory.get("queries") or []) if str(q).strip()]
    other_summary = str((other or {}).get("summary") or "另一件事").strip() or "另一件事"
    hint = detail[:40] if detail else summary
    return {
        "direct": existing + [
            f"关于{summary}，你还记得哪些细节？",
            f"请说说{summary}的具体情况。",
            f"{summary}是怎么回事？",
        ],
        "colloquial": [
            f"哎，{summary}那事儿我有点记不清了，具体是啥来着？",
            f"我平时和{summary}有关的那点事，你还有印象吗？",
            f"随口问下，{hint}那个安排到底是怎么说的？",
        ],
        "scenario": [
            f"如果待会儿要用到{summary}的信息，你会怎么提醒我？",
            f"帮我按{summary}的情况安排一下接下来的事。",
            f"遇到和{summary}有关的场景时，我应该注意什么？",
        ],
        "correction": [
            f"我是不是记错了，{summary}其实不是我想的那样吧？",
            f"有人说{summary}完全相反，你快帮我纠正一下。",
            f"等等，{summary}的细节是不是和我刚说的不一样？",
        ],
        "cross": [
            f"关于{summary}和{other_summary}，这两件事分别是什么？",
            f"把{summary}和{other_summary}放在一起看，有哪些要注意的？",
            f"如果同时提到{summary}以及{other_summary}，你还记得哪些要点？",
        ],
    }


def fallback_queries(memory: Mapping[str, Any], count: int, *others: Mapping[str, Any]) -> list[dict[str, str]]:
    """Deterministic style-balanced fallback queries."""
    other = others[0] if others else None
    pool = _template_queries(memory, other)
    out: list[dict[str, str]] = []
    per_style: dict[str, list[str]] = {}
    for style in STYLES:
        items = []
        seen: set[str] = set()
        for q in pool.get(style, []):
            if q not in seen:
                seen.add(q)
                items.append(q)
        per_style[style] = items
    idx = 0
    while len(out) < count:
        style = STYLES[idx % len(STYLES)]
        items = per_style[style]
        item_idx = idx // len(STYLES)
        if item_idx < len(items):
            query = items[item_idx]
        else:
            base = items[item_idx % len(items)] if items else f"关于{memory.get('summary', '这件事')}呢？"
            query = base.rstrip("？?。.!！") + f"（换个问法 {item_idx + 1}）？"
        if query not in {x["query"] for x in out}:
            out.append({"style": style, "query": query})
        idx += 1
    return out[:count]


def synthesize_queries(
    chat_fn: ChatFn,
    memory: Mapping[str, Any],
    all_memories: Sequence[Mapping[str, Any]] = (),
    *,
    count: int = DEFAULT_QUERIES_PER_MEMORY,
    seed: int = 1234,
) -> list[dict[str, str]]:
    """Ask the live model for diverse queries, with deterministic fallback."""
    rng = random.Random(seed)
    others = [m for m in all_memories if str(m.get("id")) != str(memory.get("id"))]
    other_summaries = "、".join(str(m.get("summary") or "") for m in others[:4]) or "其他相关记忆"
    system = (
        "你是训练数据增强助手。请围绕用户的一条长期记忆生成高度多样化、自然的中文问法。 "
        "只输出 JSON 数组，每项形如 {\"style\": \"direct|colloquial|scenario|correction|cross\", \"query\": \"问题\"}。"
    )
    user = (
        f"长期记忆：{memory.get('summary', '')}；细节：{memory.get('detail', '')}。\n"
        f"可交叉的其他记忆：{other_summaries}。\n"
        f"请生成 {count} 条问法，必须覆盖 5 种风格：direct（直接询问）、colloquial（口语/模糊/间接）、"
        "scenario（场景带入）、correction（纠错/反问）、cross（跨记忆交叉组合），且尽量互不重复。"
    )
    synthesized: list[dict[str, str]] = []
    try:
        text = chat_fn(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            max_tokens=min(3000, 600 + count * 35), temperature=0.7,
            reasoning_effort="off", moemem_context=False,
        )
        match = re.search(r"\[[\s\S]*\]", str(text or ""))
        raw = json.loads(match.group(0)) if match else []
        seen: set[str] = set()
        for item in raw if isinstance(raw, list) else []:
            if not isinstance(item, Mapping):
                continue
            query = str(item.get("query") or "").strip()
            if len(query) < 2 or len(query) > 300 or query in seen:
                continue
            style = str(item.get("style") or "").strip().lower()
            if style not in STYLES:
                style = STYLES[len(synthesized) % len(STYLES)]
            seen.add(query)
            synthesized.append({"style": style, "query": query})
    except Exception as exc:
        # Fall back to deterministic templates; keep augmentation usable offline.
        print(f"[augment] query synthesis fallback for {memory.get('id')}: {exc}", file=sys.stderr)
    fallback = fallback_queries(memory, count, *others)
    result: list[dict[str, str]] = []
    seen = set()
    # Ensure each style is present before trimming to count.
    for style in STYLES:
        for item in synthesized:
            if item["style"] == style and item["query"] not in seen:
                seen.add(item["query"]); result.append(item); break
    for item in synthesized:
        if len(result) >= count:
            break
        if item["query"] not in seen:
            seen.add(item["query"]); result.append(item)
    for item in fallback:
        if len(result) >= count:
            break
        if item["query"] not in seen:
            seen.add(item["query"]); result.append(item)
    rng.shuffle(result)
    return result[:count]


def split_heldout(
    queries: Sequence[Mapping[str, str]],
    *,
    ratio: float = DEFAULT_HELDOUT_RATIO,
    min_heldout: int = 3,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Per-memory style-stratified held-out split (never trained)."""
    items = [{"style": str(q.get("style") or "direct"), "query": str(q.get("query") or "")} for q in queries if str(q.get("query") or "").strip()]
    n = len(items)
    if n == 0:
        return [], []
    if n == 1:
        return items, []
    target = int(round(n * max(0.0, min(0.9, float(ratio)))))
    if n >= 10:
        target = max(min(min_heldout, n - 1), target)
    target = max(1, min(n - 1, target))
    by_style: dict[str, list[int]] = {s: [] for s in STYLES}
    for idx, item in enumerate(items):
        by_style.setdefault(item["style"], []).append(idx)
    chosen: list[int] = []
    progress = True
    while len(chosen) < target and progress:
        progress = False
        for style in STYLES:
            bucket = [i for i in by_style.get(style, []) if i not in chosen]
            if bucket and len(chosen) < target:
                # Space selections across the style bucket.
                pos = len([c for c in chosen if items[c]["style"] == style])
                chosen.append(bucket[0])
                progress = True
    if len(chosen) < target:
        for idx in range(n):
            if idx not in chosen:
                chosen.append(idx)
                if len(chosen) >= target:
                    break
    chosen_set = set(chosen)
    held = [items[i] for i in range(n) if i in chosen_set]
    train = [items[i] for i in range(n) if i not in chosen_set]
    return train, held


def _ensure_unique_queries(memory: Mapping[str, Any], queries: Sequence[Mapping[str, str]]) -> list[dict[str, str]]:
    seen: set[str] = set()
    out: list[dict[str, str]] = []
    for item in queries:
        q = str(item.get("query") or "").strip() if isinstance(item, Mapping) else str(item).strip()
        if not q or q in seen:
            continue
        seen.add(q)
        style = str(item.get("style") or STYLES[len(out) % len(STYLES)]) if isinstance(item, Mapping) else STYLES[len(out) % len(STYLES)]
        out.append({"style": style if style in STYLES else STYLES[len(out) % len(STYLES)], "query": q})
    return out


def default_generic_prompts(count: int = DEFAULT_GENERIC_COUNT, seed: int = 1234) -> list[str]:
    """Return at least ``count`` diverse generic anchor prompts."""
    topics = [
        "用 Python 写一个判断回文数的函数。",
        "解释一下什么是质数，并举例。",
        "用三句话解释光合作用。",
        "Python 里列表和元组的区别是什么？",
        "一个三角形两边长 3 和 4，夹角 90 度，斜边多长？",
        "写一句关于秋天的五言诗。",
        "把 25 乘以 16 并解释计算过程。",
        "什么是数据库索引？用简单的话说明。",
        "给一个零基础的人解释什么是递归。",
        "世界最高的山峰是哪座？海拔大约多少？",
        "写一个 SQL 查询：查询学生表里成绩大于 90 的学生姓名。",
        "讲一个简短的笑话。",
        "如何把二进制 1011 转成十进制？",
        "解释 HTTP 和 HTTPS 的主要区别。",
        "用一句话总结水的循环过程。",
        "JavaScript 里 let 和 const 有什么区别？",
        "12 个苹果分给 4 个人，每人几个？",
        "介绍一下唐诗和宋词的主要形式差异。",
        "写一个 bash 命令列出当前目录下最大的 5 个文件。",
        "为什么天空是蓝色的？",
        "用简单例子说明什么是面向对象编程。",
        "计算 1 到 10 的和。",
        "如何检查一个字符串是否是合法的邮箱地址？",
        "编一个关于猫的短故事。",
        "解释一下什么是通货膨胀。",
        "Linux 中 chmod 755 表示什么权限？",
        "一杯咖啡和一杯茶，哪个通常含咖啡因更多？",
        "写一个函数返回斐波那契数列的前 n 项。",
        "用通俗的话解释牛顿第三定律。",
        "推荐一个适合周末做的户外活动，并说明理由。",
    ]
    try:
        from .generic import GENERIC_PROMPTS as _GEN
        for p in _GEN:
            if p not in topics:
                topics.append(p)
    except Exception:
        pass
    extras = [
        "用一个生活化的比喻解释机器学习。", "什么是 JSON？给个小例子。",
        "如何让代码更易读？列出三条建议。", "写一句鼓励朋友的话。",
        "解释一下什么是缓存。", "8 的平方是多少？", "列出三种常见的排序算法。",
        "太阳系里最大的行星是哪颗？", "如何用 Python 读取一个文本文件？",
        "简述活着和生活的区别。", "解释一下什么是原子。", "如何快速记住一个陌生的单词？",
        "写一个简单的正则表达式匹配数字。", "解释一下什么是接口。", "一个立方体的体积怎么算？",
        "描述一下四季变化的原因。", "写一个处理除零错误的 Python 片段。", "给出三个健康饮食建议。",
        "解释一下什么是版本控制。", "写一段 SQL 统计每个班级的人数。", "什么是用户体验？",
        "如何判断一个数是否是偶数？", "推荐两本经典书籍并说明理由。", "简述云计算是什么。",
        "写一个函数交换两个变量的值。", "解释一下什么是概率。", "比较猫和狗作为宠物的优缺点。",
        "如何用 git 撤销最近一次提交但保留修改？", "把这句话翻译成英文：今天天气很好。",
        "解释一下什么是操作系统。", "举一个日常生活中的算法例子。", "如何保持专注？给出两条建议。",
    ]
    rng = random.Random(seed)
    pool = list(dict.fromkeys(topics + extras))
    while len(pool) < count:
        idx = len(pool)
        pool.append(f"请用两三句话回答第 {idx + 1} 个通用知识小问题：说一说你熟悉的一种自然现象。")
    rng.shuffle(pool)
    return pool[:max(0, int(count))]


def teacher_answer(chat_fn: ChatFn, memory: Mapping[str, Any], query: str, *, max_tokens: int = 256) -> str:
    """Teacher answer with the [MoEMem 长期记忆] system prompt."""
    messages = [
        {"role": "system", "content": build_memory_prompt(memory)},
        {"role": "user", "content": query},
    ]
    last_err: Exception | None = None
    for _ in range(2):
        try:
            answer = chat_fn(messages, max_tokens=max_tokens, temperature=0.0, reasoning_effort="off", moemem_context=False)
        except Exception as exc:
            last_err = exc
            continue
        answer = strip_thinking(answer)
        if answer:
            return answer
        last_err = AugmentError("teacher returned an empty answer")
    raise AugmentError(f"teacher answer failed for query {query!r}: {last_err}")


def generic_answer(chat_fn: ChatFn, prompt: str, *, max_tokens: int = 256) -> str:
    last_err: Exception | None = None
    for _ in range(2):
        try:
            answer = chat_fn([{"role": "user", "content": prompt}], max_tokens=max_tokens, temperature=0.0, reasoning_effort="off", moemem_context=False)
        except Exception as exc:
            last_err = exc
            continue
        answer = strip_thinking(answer)
        if answer:
            return answer
        last_err = AugmentError("generic answer was empty")
    raise AugmentError(f"generic anchor answer failed for {prompt!r}: {last_err}")


def build_attribution_samples(
    *,
    count: int = DEFAULT_ATTRIBUTION_COUNT,
    seed: int = 1234,
) -> list[dict[str, Any]]:
    """Return lightweight memory-attribution QA samples teaching natural recall provenance."""
    n = max(0, int(count))
    if n == 0:
        return []
    pairs = list(ATTRIBUTION_PAIRS)
    rng = random.Random(seed)
    rng.shuffle(pairs)
    selected = pairs[:n]
    return [
        {
            "kind": "memory",
            "split": "train",
            "memory_id": ATTRIBUTION_MEMORY_ID,
            "query": query,
            "style": "attribution",
            "answer": answer,
            "memory": dict(ATTRIBUTION_MEMORY),
            "sample_weight": 1.0,
        }
        for query, answer in selected
    ]


def build_pushback_samples(
    *,
    count: int = DEFAULT_PUSHBACK_COUNT,
    seed: int = 1234,
) -> list[dict[str, Any]]:
    """Return samples teaching polite insistence when challenged with wrong info."""
    n = max(0, int(count))
    if n == 0:
        return []
    pairs = list(PUSHBACK_PAIRS)
    rng = random.Random(seed)
    rng.shuffle(pairs)
    selected = pairs[:n]
    return [
        {
            "kind": "memory",
            "split": "train",
            "memory_id": PUSHBACK_MEMORY_ID,
            "query": query,
            "style": "pushback",
            "answer": answer,
            "memory": dict(PUSHBACK_MEMORY),
            "sample_weight": 1.5,
        }
        for query, answer in selected
    ]


def build_augmented_dataset(
    chat_fn: ChatFn,
    memories: Sequence[Mapping[str, Any]],
    *,
    queries_per_memory: int = DEFAULT_QUERIES_PER_MEMORY,
    heldout_ratio: float = DEFAULT_HELDOUT_RATIO,
    generic_prompts: Sequence[str] | None = None,
    generic_count: int = DEFAULT_GENERIC_COUNT,
    attribution_count: int = DEFAULT_ATTRIBUTION_COUNT,
    pushback_count: int = DEFAULT_PUSHBACK_COUNT,
    seed: int = 1234,
    on_progress: Callable[[str, int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Synthesize memory queries, teacher answers, held-out split and generic anchors."""
    if not memories:
        raise AugmentError("no memories to augment")
    count = max(5, int(queries_per_memory))
    train_samples: list[dict[str, Any]] = []
    heldout_samples: list[dict[str, Any]] = []
    generic_samples: list[dict[str, Any]] = []
    memory_meta = {str(m.get("id")): dict(m) for m in memories}
    total = len(memories)
    for idx, memory in enumerate(memories):
        memory_id = str(memory.get("id") or f"m{idx}")
        if on_progress:
            on_progress("queries", idx, total, f"synthesizing queries for {memory_id}")
        queries = synthesize_queries(chat_fn, memory, memories, count=count, seed=seed + idx)
        train_q, held_q = split_heldout(queries, ratio=heldout_ratio)
        seen_train = {q["query"] for q in train_q}
        for q in held_q:
            if q["query"] in seen_train:
                continue
            answer = teacher_answer(chat_fn, memory, q["query"])
            heldout_samples.append({
                "kind": "memory", "split": "heldout", "memory_id": memory_id,
                "query": q["query"], "style": q["style"], "answer": answer,
                "memory": {k: memory.get(k) for k in ("id", "summary", "detail", "category", "pinned")},
                "sample_weight": 1.5 if memory.get("pinned") else 1.0,
            })
        for q in train_q:
            answer = teacher_answer(chat_fn, memory, q["query"])
            train_samples.append({
                "kind": "memory", "split": "train", "memory_id": memory_id,
                "query": q["query"], "style": q["style"], "answer": answer,
                "memory": {k: memory.get(k) for k in ("id", "summary", "detail", "category", "pinned")},
                "sample_weight": 1.5 if memory.get("pinned") else 1.0,
            })
        if on_progress:
            on_progress("answers", idx + 1, total, f"collected {memory_id}: train={len(train_q)} heldout={len(held_q)}")
    prompts = [str(p).strip() for p in (generic_prompts or []) if str(p).strip()]
    defaults = default_generic_prompts(max(generic_count, len(prompts)), seed=seed)
    seen_prompts = set(prompts)
    for prompt in defaults:
        if len(prompts) >= max(int(generic_count), 1):
            break
        if prompt not in seen_prompts:
            seen_prompts.add(prompt)
            prompts.append(prompt)
    generic_target = max(int(generic_count), len(prompts)) if generic_prompts else max(int(generic_count), 1)
    prompts = prompts[:max(generic_target, len(generic_prompts or []))]
    gtotal = len(prompts)
    for idx, prompt in enumerate(prompts):
        if on_progress:
            on_progress("generic", idx, gtotal, f"generic anchor {idx + 1}/{gtotal}")
        answer = generic_answer(chat_fn, prompt)
        generic_samples.append({
            "kind": "generic", "split": "train", "memory_id": "", "query": prompt,
            "style": "generic", "answer": answer, "memory": None, "sample_weight": 1.0,
        })
    attribution_samples = build_attribution_samples(count=attribution_count, seed=seed)
    pushback_samples = build_pushback_samples(count=pushback_count, seed=seed)
    if on_progress:
        on_progress("done", 1, 1, f"augmented {len(train_samples)} memory train, {len(attribution_samples)} attribution, {len(pushback_samples)} pushback, {len(heldout_samples)} heldout, {len(generic_samples)} generic")
    return {
        "memories": memory_meta,
        "train_memory": train_samples,
        "attribution": attribution_samples,
        "pushback": pushback_samples,
        "heldout": heldout_samples,
        "generic": generic_samples,
        "train": train_samples + attribution_samples + pushback_samples + generic_samples,
        "settings": {
            "queries_per_memory": count, "heldout_ratio": heldout_ratio,
            "generic_count": len(generic_samples),
            "attribution_count": len(attribution_samples),
            "pushback_count": len(pushback_samples),
            "seed": seed, "styles": list(STYLES),
        },
    }


def write_jsonl(path: str | Path, rows: Sequence[Mapping[str, Any]]) -> int:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(dict(row), ensure_ascii=False) + "\n")
    return len(rows)


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            text = line.strip()
            if text:
                rows.append(json.loads(text))
    return rows


def save_augmented_dataset(out_dir: str | Path, dataset: Mapping[str, Any]) -> dict[str, str]:
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    paths = {
        "train": root / "train.jsonl",
        "train_memory": root / "train_memory.jsonl",
        "generic_train": root / "generic_train.jsonl",
        "heldout_val": root / "heldout_val.jsonl",
        "manifest": root / "manifest.json",
    }
    write_jsonl(paths["train"], dataset.get("train", []))
    write_jsonl(paths["train_memory"], dataset.get("train_memory", []))
    write_jsonl(paths["generic_train"], dataset.get("generic", []))
    write_jsonl(paths["heldout_val"], dataset.get("heldout", []))
    manifest = {
        "settings": dataset.get("settings", {}),
        "counts": {
            "train_memory": len(dataset.get("train_memory", [])),
            "attribution": len(dataset.get("attribution", [])),
            "generic": len(dataset.get("generic", [])),
            "train": len(dataset.get("train", [])),
            "heldout": len(dataset.get("heldout", [])),
        },
        "memory_ids": sorted({str(r.get("memory_id")) for r in dataset.get("train_memory", []) if r.get("memory_id")}),
        "heldout_memory_ids": sorted({str(r.get("memory_id")) for r in dataset.get("heldout", []) if r.get("memory_id")}),
    }
    paths["manifest"].write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {k: str(v) for k, v in paths.items()}


def _load_memories(path: str | Path) -> list[dict[str, Any]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, list):
        return [dict(m) for m in data if isinstance(m, Mapping)]
    if isinstance(data, Mapping):
        if isinstance(data.get("train"), Mapping) and isinstance(data["train"].get("memories"), list):
            return [dict(m) for m in data["train"]["memories"] if isinstance(m, Mapping)]
        if isinstance(data.get("memories"), list):
            return [dict(m) for m in data["memories"] if isinstance(m, Mapping)]
    raise AugmentError(f"cannot find a memories list in {path}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m moemem_trainer.augment", description="MoEMem v3 data augmentation")
    parser.add_argument("--memories", required=True, help="JSON file with a memories list or a job JSON")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8081")
    parser.add_argument("--api-key", default="")
    parser.add_argument("--model", default="")
    parser.add_argument("--queries-per-memory", type=int, default=DEFAULT_QUERIES_PER_MEMORY)
    parser.add_argument("--heldout-ratio", type=float, default=DEFAULT_HELDOUT_RATIO)
    parser.add_argument("--generic-count", type=int, default=DEFAULT_GENERIC_COUNT)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args(argv)
    memories = _load_memories(args.memories)
    chat_fn = make_http_chat_fn(args.base_url, args.api_key, model=args.model)
    dataset = build_augmented_dataset(
        chat_fn, memories, queries_per_memory=args.queries_per_memory,
        heldout_ratio=args.heldout_ratio, generic_count=args.generic_count, seed=args.seed,
        on_progress=lambda stage, done, total, msg: print(f"[augment] {stage} {done}/{total} {msg}", file=sys.stderr),
    )
    paths = save_augmented_dataset(args.output_dir, dataset)
    print(json.dumps({"ok": True, "paths": paths, "settings": dataset["settings"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
