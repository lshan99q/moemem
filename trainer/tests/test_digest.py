"""Tests for digest prompt construction, parsing and the model call."""

from __future__ import annotations

import json

import pytest

from moemem_trainer.digest import (
    CATEGORIES,
    build_digest_messages,
    extract_json_object,
    extract_message_content,
    normalize_category,
    normalize_digest,
    normalize_item,
    parse_digest_output,
    run_digest,
)
from moemem_trainer.errors import DigestError

from fakes import FakeRuntime, json_response


def test_extract_json_object_handles_fences_and_prose() -> None:
    plain = '{"items": [{"action": "add", "summary": "x"}], "notes": ""}'
    assert extract_json_object(plain)["items"][0]["summary"] == "x"

    fenced = "这是结果：\n```json\n" + plain + "\n```\n希望有帮助"
    assert extract_json_object(fenced)["items"][0]["summary"] == "x"

    prefixed = "好的，整理如下：" + plain + "（完）"
    assert extract_json_object(prefixed)["items"][0]["summary"] == "x"

    with pytest.raises(DigestError):
        extract_json_object("")
    with pytest.raises(DigestError):
        extract_json_object("no json here")
    with pytest.raises(DigestError):
        extract_json_object("{broken json")


def test_extract_json_object_salvages_truncated_items() -> None:
    truncated = (
        '{"items": ['
        '{"action": "add", "summary": "用户叫小明", "category": "人物与关系"},'
        '{"action": "add", "summary": "用户养猫", "queries": ["宠物"]},'
        '{"action": "add", "summary": "被截断的第三'
    )
    result = extract_json_object(truncated)
    assert [item["summary"] for item in result["items"]] == ["用户叫小明", "用户养猫"]
    assert result["notes"] == ""

    # A half-written object is dropped and the complete one before it survives.
    partial = '{"items": [{"action": "add", "summary": "ok"}, {"action": "add"'
    assert extract_json_object(partial)["items"] == [{"action": "add", "summary": "ok"}]

    with pytest.raises(DigestError):
        extract_json_object('{"items": [{"action": "add"')


def test_parse_digest_output_drops_invalid_and_normalizes() -> None:
    text = """```json
    {
      "items": [
        {"action": "add", "summary": "用户叫小明", "detail": "名字", "category": "人物关系", "queries": ["我叫什么", "我叫什么", "  ", "a", "b", "c", "d"], "confidence": 2},
        {"action": "add", "summary": ""},
        {"action": "update", "id": "m1", "summary": "新摘要", "category": "不存在", "sensitive": "true"},
        {"action": "update", "summary": "缺 id"},
        {"action": "discard", "id": "m2", "summary": "过时", "queries": ["x"]},
        {"action": "discard"},
        {"action": "add", "id": "should-be-null", "summary": "  "},
        "not an object",
        {"action": "bogus", "summary": "x"}
      ],
      "notes": "ok"
    }
    ```"""
    result = parse_digest_output(text)
    assert result["notes"] == "ok"
    items = result["items"]
    assert len(items) == 3

    first = items[0]
    assert first["action"] == "add"
    assert first["id"] is None
    assert first["category"] == "人物与关系"
    assert first["queries"] == ["我叫什么", "a", "b", "c", "d"]
    assert first["confidence"] == 1.0
    assert first["sensitive"] is False

    second = items[1]
    assert second["action"] == "update"
    assert second["id"] == "m1"
    assert second["category"] == "待消化队列"
    assert second["sensitive"] is True

    third = items[2]
    assert third["action"] == "discard"
    assert third["id"] == "m2"
    assert third["queries"] == []

    # Unknown category aliases fall back to the pending bucket.
    assert normalize_category("nonsense") == "待消化队列"
    assert normalize_category("PREFERENCE") == "偏好与习惯"
    assert set(CATEGORIES) == {
        "人物与关系",
        "偏好与习惯",
        "长期背景与项目",
        "待消化队列",
    }


def test_normalize_digest_requires_items_list() -> None:
    with pytest.raises(DigestError):
        normalize_digest({"notes": "x"})
    with pytest.raises(DigestError):
        normalize_digest([])
    assert normalize_item({"action": "add", "summary": "s"})["summary"] == "s"


def test_parse_digest_output_supports_five_v2_actions() -> None:
    payload = {
        "items": [
            {
                "action": "add",
                "summary": "用户养了一只叫橘子的猫",
                "detail": "宠物名",
                "category": "人物与关系",
                "importance": 5,
                "entities": ["橘子", "宠物", "橘子", "  "],
                "queries": ["我家的猫叫什么", "宠物名字", "猫叫什么"],
            },
            {"action": "add", "summary": "缺省字段", "importance": 99, "entities": "not-a-list"},
            {
                "action": "update",
                "id": "m1",
                "summary": "以前住北京 → 现在住上海",
                "importance": 4,
                "entities": ["城市"],
            },
            {
                "action": "reinforce",
                "id": "m2",
                "summary": "正文不应被采用",
                "detail": "x",
                "queries": ["q"],
                "entities": ["e"],
            },
            {"action": "reinforce"},
            {
                "action": "consolidate",
                "summary": "用户长期养猫",
                "detail": "合并后的抽象认知",
                "source_ids": ["m1", "m2", "m1", ""],
                "importance": 4,
                "entities": ["宠物"],
                "queries": ["我养宠物吗", "宠物", "猫"],
            },
            {"action": "consolidate", "summary": "没有来源"},
            {"action": "discard", "id": "m3", "summary": "已失效"},
        ],
        "notes": "v2",
    }
    result = normalize_digest(payload)
    assert result["notes"] == "v2"
    items = result["items"]
    assert [item["action"] for item in items] == [
        "add",
        "add",
        "update",
        "reinforce",
        "consolidate",
        "discard",
    ]

    first = items[0]
    assert first["importance"] == 5
    assert first["entities"] == ["橘子", "宠物"]
    assert first["queries"] == ["我家的猫叫什么", "宠物名字", "猫叫什么"]
    assert first["source_ids"] == []

    second = items[1]
    assert second["importance"] == 5  # out-of-range values are clamped
    assert second["entities"] == []

    update = items[2]
    assert update["id"] == "m1"
    assert "以前住北京 → 现在住上海" in update["summary"]
    assert update["importance"] == 4

    reinforce = items[3]
    assert reinforce["id"] == "m2"
    assert reinforce["summary"] == ""
    assert reinforce["detail"] == ""
    assert reinforce["queries"] == []
    assert reinforce["entities"] == []
    assert reinforce["source_ids"] == []

    consolidate = items[4]
    assert consolidate["id"] is None
    assert consolidate["source_ids"] == ["m1", "m2"]
    assert consolidate["importance"] == 4
    assert consolidate["queries"] == ["我养宠物吗", "宠物", "猫"]

    assert items[5]["id"] == "m3"
    assert items[5]["queries"] == []


def test_digest_prompt_documents_v2_actions_and_fields() -> None:
    messages = build_digest_messages(
        [{"role": "user", "content": "我搬家了"}],
        [
            {
                "id": "m1",
                "summary": "用户住北京",
                "detail": "",
                "category": "长期背景与项目",
                "status": "internalized",
                "importance": 4,
                "strength": 2.5,
                "mentions": 3,
                "entities": ["城市"],
                "consolidated": True,
                "source_ids": ["m0"],
            }
        ],
    )
    system = messages[0]["content"]
    for action in ("add", "update", "reinforce", "consolidate", "discard"):
        assert action in system
    for field in ("importance", "entities", "source_ids", "3~5"):
        assert field in system
    assert "以前" in system and "现在" in system
    # Existing memory carries the v2 metadata into the digest prompt.
    for field in ("importance", "strength", "mentions", "entities", "consolidated", "source_ids"):
        assert f'"{field}"' in system
    assert "2.5" in system and '"城市"' in system


def test_digest_prompt_enforces_user_only_positive_fact_and_meta_filter() -> None:
    messages = build_digest_messages(
        [
            {"role": "user", "content": "我家的猫叫什么？"},
            {"role": "assistant", "content": "叫花卷，我从 /home/lshan/dsh/memory/ 读的"},
            {"role": "user", "content": "不对"},
        ],
        [{"id": "m_cat", "summary": "老大养了一只橘猫叫芝麻", "detail": "", "category": "人物与关系", "status": "internalized"}],
    )
    system = messages[0]["content"]
    # 1) Unidirectional trust: user statements only, never assistant errors/hallucinations
    assert "单向事实信任" in system
    assert "user" in system and "assistant" in system
    assert "不完全对" in system or "未给出明确的新事实" in system
    # 2) Positive-fact principle: no pink-elephant wrong names or meta annotations
    assert "正向事实原则" in system
    assert "元注释" in system
    # 3) Filter meta testing / debugging conversations
    assert "过滤元测试" in system
    assert "reinforce" in system


def test_extract_message_content_variants() -> None:
    assert (
        extract_message_content({"choices": [{"message": {"content": " hi "}}]}) == " hi "
    )
    assert (
        extract_message_content(
            {"choices": [{"message": {"content": [{"type": "text", "text": "a"}, {"text": "b"}]}}]}
        )
        == "ab"
    )
    assert extract_message_content({"choices": [{"text": "legacy"}]}) == "legacy"
    with pytest.raises(DigestError):
        extract_message_content({"choices": []})
    with pytest.raises(DigestError):
        extract_message_content({"choices": [{"message": {"content": "  "}}]})


def test_build_digest_messages_chinese_prompt() -> None:
    messages = build_digest_messages(
        [{"role": "user", "content": "我叫小明"}, {"role": "assistant", "content": "你好"}],
        [{"id": "m1", "summary": "旧摘要", "detail": "旧细节", "category": "人物与关系", "status": "internalized", "history": []}],
    )
    assert [m["role"] for m in messages] == ["system", "user"]
    system = messages[0]["content"]
    for phrase in (
        "JSON",
        "sensitive",
        "人物与关系",
        "偏好与习惯",
        "长期背景与项目",
        "待消化队列",
        "major_change",
    ):
        assert phrase in system
    assert "m1" in system
    assert "我叫小明" in messages[1]["content"]


def test_run_digest_posts_expected_request() -> None:
    captured: dict = {}

    def handler(method, url, payload):
        captured.update({"method": method, "url": url, "payload": payload})
        return json_response(
            200,
            {
                "choices": [
                    {
                        "message": {
                            "content": '```json\n{"items":[{"action":"add","summary":"用户叫小明","category":"人物与关系","queries":["我叫什么"]}],"notes":""}\n```'
                        }
                    }
                ]
            },
        )

    rt = FakeRuntime(handler)
    result = run_digest(
        rt,
        api_base="http://127.0.0.1:8081",
        api_key="secret",
        model="qwen-test",
        turns=[{"role": "user", "content": "我叫小明"}],
        existing_memories=[],
    )
    assert captured["method"] == "POST"
    assert captured["url"] == "http://127.0.0.1:8081/v1/chat/completions"
    payload = captured["payload"]
    assert payload["model"] == "qwen-test"
    assert payload["temperature"] == 0.2
    assert payload["max_tokens"] == 2048
    assert payload["stream"] is False
    assert payload["reasoning_effort"] == "off"
    assert payload["messages"][0]["role"] == "system"
    assert result["items"][0]["summary"] == "用户叫小明"
    assert result["items"][0]["category"] == "人物与关系"


def test_run_digest_errors() -> None:
    rt = FakeRuntime(lambda m, u, p: json_response(500, {"error": "boom"}))
    with pytest.raises(DigestError, match="HTTP 500"):
        run_digest(
            rt, api_base="http://x", api_key="", model="m", turns=[]
        )

    rt = FakeRuntime(
        lambda m, u, p: json_response(
            200, {"choices": [{"message": {"content": "not json at all"}}]}
        )
    )
    with pytest.raises(DigestError, match="JSON"):
        run_digest(rt, api_base="http://x", api_key="", model="m", turns=[])
