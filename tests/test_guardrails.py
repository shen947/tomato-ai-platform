import json
import logging

import pytest

from tests.conftest import auth
from tomato.gateway.guardrails import RedactingFormatter, Redactor, keyword_match


def ask(client, key, content="hi", **extra):
    body = {"model": "auto", "messages": [{"role": "user", "content": content}], **extra}
    return client.post("/v1/chat/completions", json=body, headers=auth(key))


# ---------- PII
@pytest.mark.parametrize("text,kind", [
    ("9876543210", "PHONE"), ("98765 43210", "PHONE"), ("987-654-3210", "PHONE"), ("9876 543 210", "PHONE"),
    ("09876543210", "PHONE"), ("+91 98765 43210", "PHONE"), ("+91-9876543210", "PHONE"), ("919876543210", "PHONE"),
    ("+1 (415) 555-0132", "PHONE"), ("priya.s+x@mail.example.co.in", "EMAIL"),
    ("1234 5678 9012", "AADHAAR"), ("2345-6789-0123", "AADHAAR"), ("234567890123", "AADHAAR"),
    ("ABCDE1234F", "PAN"), ("abcde1234f", "PAN"), ("4111 1111 1111 1111", "CARD"),
])
def test_pii_formats(text, kind):
    assert Redactor().text(f"it is {text}, ok") == f"it is [{kind}_1], ok"
    assert Redactor().text(json.dumps({"v": text})) == json.dumps({"v": f"[{kind}_1]"})


@pytest.mark.parametrize("text", [
    "order 48213 for ₹1,249.50 on 22-12-2026", "sizes 8 10 20 30 400", "pi is 3.14159265358979", "ORD-2026-000123",
    "call_9f8e7d6c5b4a", "2026-12-22T20:06:00", "1766414760000",
])
def test_ordinary_numbers_are_left_alone(text):
    assert Redactor().text(text) == text


def test_same_value_same_placeholder():
    assert Redactor().text("98765 43210, 9876543210 and 8765432109") == "[PHONE_1], [PHONE_1] and [PHONE_2]"


def test_provider_never_sees_pii_anywhere(client, api_key, upstream):
    call = {"id": "call_1", "type": "function", "function": {"name": "f", "arguments": '{"phone": "9876543210"}'}}
    messages = [
        {"role": "system", "content": "customer email a@b.com"},
        {"role": "user", "content": [{"type": "text", "text": "my PAN is ABCDE1234F"}]},
        {"role": "assistant", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "call_1", "content": '{"aadhaar": "2345 6789 0123"}'}]
    r = client.post("/v1/chat/completions", headers=auth(api_key),
                    json={"model": "auto", "messages": messages, "user": "9876543210"})
    sent = json.dumps(upstream.calls[-1][1])
    assert not [s for s in ("9876543210", "a@b.com", "ABCDE1234F", "2345 6789 0123") if s in sent]
    assert r.headers["x-tomato-redacted"] == "aadhaar=1,email=1,pan=1,phone=1"


def test_logs_are_redacted_including_tracebacks():
    try:
        raise ValueError("bad input from 9876543210")
    except ValueError:
        import sys
        record = logging.LogRecord("x", logging.ERROR, "f", 1, "user %s failed", ("a@b.com",), sys.exc_info())
    out = RedactingFormatter(logging.Formatter("%(message)s")).format(record)
    assert "a@b.com" not in out and "9876543210" not in out and "[PHONE_1]" in out


# ---------- blocked topics
def test_keyword_rules():
    assert keyword_match("Best cryptocurrency?", ["crypto"]) == "crypto"
    assert keyword_match("Is the warranty valid?", ["war"]) is None


def test_blocked_topic(client, upstream):
    key = client.post("/api/eval/team", json={"blocked_topics": ["crypto"]}).json()["api_key"]
    r = ask(client, key, "should I buy crypto?")
    assert r.status_code == 400 and r.json()["error"]["code"] == "blocked_topic"
    assert upstream.calls == []  # keyword hit: no provider was called at all

    upstream.blocked_topic = "crypto"  # no keyword, but the classifier recognises it
    r = ask(client, key, "which coin will go up next week?", stream=True)
    assert r.status_code == 400 and r.headers["x-tomato-topic-check"] == "classifier"

    upstream.blocked_topic = None
    assert ask(client, key, "where is my order?").status_code == 200
    calls = len(upstream.calls)
    assert ask(client, key, "where is my order?").headers["x-tomato-topic-check"] == "cached"
    assert len(upstream.calls) == calls + 1  # verdict reused: only the chat call
    assert client.get("/v1/usage", headers=auth(key)).json()["tokens_used"] == 30  # checks are not billed


# ---------- JSON schema
SCHEMA = {"type": "json_schema", "json_schema": {"name": "refund", "schema": {
    "type": "object", "required": ["amount"], "properties": {"amount": {"type": "number"}}}}}


def test_valid_json_is_cleaned_but_not_repaired(client, api_key, upstream):
    upstream.replies = ['```json\n{"amount": 120}\n```']
    r = ask(client, api_key, response_format=SCHEMA)
    assert json.loads(r.json()["choices"][0]["message"]["content"]) == {"amount": 120}
    assert len(upstream.calls) == 1


def test_one_repair_retry(client, api_key, upstream):
    upstream.replies = ['{"amount": "a lot"}', '{"amount": 120}']
    r = ask(client, api_key, response_format=SCHEMA)
    assert r.status_code == 200 and r.headers["x-tomato-schema-repaired"] == "true"
    assert "$.amount" in upstream.calls[1][1]["messages"][-1]["content"]  # the model is told what was wrong
    assert r.json()["usage"]["total_tokens"] == 30
    assert client.get("/v1/usage", headers=auth(api_key)).json()["tokens_used"] == 30


def test_gives_up_after_one_repair(client, api_key, upstream):
    upstream.replies = ["nope", "still nope"]
    r = ask(client, api_key, response_format=SCHEMA)
    assert r.status_code == 502 and r.json()["error"]["code"] == "schema_validation_failed"
    assert len(upstream.calls) == 2


def test_streaming_with_schema_is_validated_too(client, api_key, upstream):
    upstream.replies = ["nope", '{"amount": 1}']
    r = ask(client, api_key, response_format=SCHEMA, stream=True)
    lines = [l[6:] for l in r.text.splitlines() if l.startswith("data: ")]
    assert lines[-1] == "[DONE]" and json.loads(lines[0])["choices"][0]["delta"]["content"] == '{"amount": 1}'


def test_broken_schema_is_a_400_and_remote_refs_are_not_fetched(client, api_key, upstream):
    bad = {"type": "json_schema", "json_schema": {"name": "x", "schema": {"type": "nonsense"}}}
    assert ask(client, api_key, response_format=bad).status_code == 400
    remote = {"type": "json_schema", "json_schema": {"name": "x", "schema": {"$ref": "http://localhost:1/s.json"}}}
    upstream.replies = ["{}", "{}"]
    assert ask(client, api_key, response_format=remote).status_code == 502


@pytest.mark.parametrize("text, expected", [
    ("मेरा नंबर ९८७६५४३२१० है", "मेरा नंबर [PHONE_1] है"),
    ("नंबर9876543210है और ९८७६५ ४३२१०", "नंबर[PHONE_1]है और [PHONE_1]"),
    ("आधार १२३४ ५६७८ ९०१२, ऑर्डर ४८२१३, ₹४५०", "आधार [AADHAAR_1], ऑर्डर ४८२१३, ₹४५०"),
    ("पैन ABCDE1234Fहै, ईमेल ravi@example.com पर", "पैन [PAN_1]है, ईमेल [EMAIL_1] पर"),
    ("फोन करो नौ आठ सात छह पाँच चार तीन दो एक शून्य पर", "फोन करो [NUMBER_1] पर"),
    ("एक नान और दो रोटी, तीन चार बार बोला", "एक नान और दो रोटी, तीन चार बार बोला"),
])
def test_hindi_text(text, expected):
    assert Redactor().text(text) == expected
