"""Built-in generic short prompts used for generic replay.

Generic samples are captured from the base model only (teacher = base), so the
memory expert learns to leave generic activations unchanged (delta -> 0) and
keep its gate closed.
"""

from __future__ import annotations

from typing import Iterable, Sequence

GENERIC_PROMPTS: tuple[str, ...] = (
    "What is the capital of France?",
    "用一句话解释什么是递归。",
    "2 + 2 = ?",
    "Write a Python function that reverses a string.",
    "What does HTTP stand for?",
    "解释一下什么是二进制搜索。",
    "What is the boiling point of water in Celsius?",
    "List three common sorting algorithms.",
    "中国的首都是哪里？",
    "What is the difference between a list and a tuple in Python?",
    "用 Python 写一个求列表最大值的函数。",
    "What is 12 * 12?",
    "What is the largest planet in the solar system?",
    "简述一下什么是机器学习。",
    "What is the time complexity of binary search?",
    "How many days are in a leap year?",
    "把 'hello world' 转换成大写。",
    "What is the chemical symbol for gold?",
    "What is a prime number? Give an example.",
    "如何用一行 Python 代码交换两个变量？",
    "What is the capital of Japan?",
    "Explain what a variable is in programming.",
    "What is 100 divided by 4?",
    "一分钟是多少秒？",
    "What is the purpose of a version control system?",
    "请用中文翻译 'Good morning'。",
    "What is the square root of 144?",
    "How do you read a JSON file in Python?",
    "What is the speed of light in a vacuum (approximately)?",
    "列举三种常见的数据结构。",
)


def unique_prompts(prompts: Iterable[str]) -> list[str]:
    """Strip, drop empties and deduplicate prompts preserving order."""

    out: list[str] = []
    seen: set[str] = set()
    for raw in prompts:
        if not isinstance(raw, str):
            continue
        text = raw.strip()
        if not text or text in seen:
            continue
        seen.add(text)
        out.append(text)
    return out


def combine_prompts(
    job_prompts: Sequence[str] | None = None,
    builtin: Sequence[str] = GENERIC_PROMPTS,
) -> list[str]:
    """Job prompts first, then the builtin list, deduplicated."""

    return unique_prompts(list(job_prompts or []) + list(builtin))


def select_generic_prompts(
    job_prompts: Sequence[str] | None,
    memory_sample_count: int,
    generic_ratio: float = 0.2,
    max_generic_prompts: int = 24,
    builtin: Sequence[str] = GENERIC_PROMPTS,
) -> list[str]:
    """Choose generic prompts per CONTRACT.md section 3.3 step 5.

    ``count = max(1, round(memory_samples * generic_ratio))`` capped by
    ``max_generic_prompts`` and the available prompt count.  When
    ``max_generic_prompts`` is 0 (explicitly disabled) no generic prompts are
    returned.
    """

    if int(max_generic_prompts) <= 0 or int(memory_sample_count) <= 0:
        return []
    combined = combine_prompts(job_prompts, builtin)
    ratio = max(0.0, float(generic_ratio))
    count = max(1, int(round(int(memory_sample_count) * ratio)))
    count = min(count, int(max_generic_prompts), len(combined))
    return combined[:count]
