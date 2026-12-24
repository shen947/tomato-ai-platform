"""Prompt registry: versioned prompt templates with variables, and a pointer to the live version.

A request names a prompt instead of carrying its text:
    {"prompt": {"id": "refund-triage", "variables": {"complaint": "..."}}}
The gateway puts the live version's messages in front of the request's own. Which version was
used is in the response header, the trace and the dashboard.
"""
import json
import re
import time
from dataclasses import dataclass

import asyncpg

VARIABLE = re.compile(r"\{\{\s*([A-Za-z_]\w*)\s*\}\}")
NAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
SETTINGS = {"model", "temperature", "top_p", "max_tokens", "response_format", "reasoning_effort"}
LIVE_CACHE_S = 5.0  # with several gateways: how long an old version may live on after a promotion


class PromptError(ValueError):
    """The caller's mistake; the message is safe to show."""


@dataclass(frozen=True)
class PromptVersion:
    prompt: str
    version: int
    messages: list[dict]
    settings: dict

    @property
    def label(self) -> str:
        return f"{self.prompt}@{self.version}"

    @property
    def variables(self) -> list[str]:
        return find_variables(self.messages)

    def render(self, values: dict) -> list[dict]:
        missing = [v for v in self.variables if v not in values]
        if missing:
            raise PromptError(f"Prompt '{self.prompt}' version {self.version} needs a value for: {', '.join(missing)}.")

        def fill(match: re.Match) -> str:
            value = values[match.group(1)]
            return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
        # One pass: a value that itself contains "{{name}}" is inserted as is, never expanded.
        return [{"role": m["role"], "content": VARIABLE.sub(fill, m["content"])} for m in self.messages]


def find_variables(messages: list[dict]) -> list[str]:
    return list(dict.fromkeys(name for m in messages for name in VARIABLE.findall(m["content"])))


def validate_version(messages, settings) -> None:
    if not isinstance(messages, list) or not messages or not all(
            isinstance(m, dict) and set(m) == {"role", "content"} and m["role"] in ("system", "user", "assistant")
            and isinstance(m["content"], str) and m["content"].strip() for m in messages):
        raise PromptError("messages must be a list of {role, content} with role system, user or assistant.")
    if not isinstance(settings, dict) or set(settings) - SETTINGS:
        raise PromptError(f"settings may only contain: {', '.join(sorted(SETTINGS))}.")


class PromptRegistry:
    def __init__(self, pool: asyncpg.Pool):
        self.pool = pool
        self._live: dict[str, tuple[float, PromptVersion]] = {}
        self._versions: dict[tuple[str, int], PromptVersion] = {}  # versions never change

    async def get(self, name: str, version: int | None = None) -> PromptVersion:
        """A given version, or the live one."""
        if version is None:
            cached = self._live.get(name)
            if cached and cached[0] > time.monotonic():
                return cached[1]
        elif (name, version) in self._versions:
            return self._versions[name, version]
        row = await self.pool.fetchrow(
            """SELECT v.prompt, v.version, v.messages, v.settings FROM prompts p
               JOIN prompt_versions v ON v.prompt = p.name AND v.version = COALESCE($2, p.live_version)
               WHERE p.name = $1""", name, version)
        if row is None:
            raise PromptError(f"There is no prompt '{name}' with " +
                              ("a live version." if version is None else f"version {version}."))
        found = PromptVersion(row["prompt"], row["version"], json.loads(row["messages"]), json.loads(row["settings"]))
        if len(self._versions) > 1000:
            self._versions.clear()
        self._versions[name, found.version] = found
        if version is None:
            self._live[name] = (time.monotonic() + LIVE_CACHE_S, found)
        return found

    async def create_version(self, name: str, messages: list[dict], settings: dict | None = None, note: str = "",
                             description: str | None = None) -> int:
        """Adds the next version, and the prompt itself if it is new. Nothing goes live by this."""
        if not NAME.fullmatch(name):
            raise PromptError("A prompt name has lower-case letters, digits, '-' and '_' (at most 64).")
        validate_version(messages, settings or {})
        async with self.pool.acquire() as db, db.transaction():
            await db.execute("INSERT INTO prompts (name, description) VALUES ($1, $2) ON CONFLICT DO NOTHING",
                             name, description or "")
            await db.execute("SELECT 1 FROM prompts WHERE name = $1 FOR UPDATE", name)  # one new version at a time
            return await db.fetchval(
                """INSERT INTO prompt_versions (prompt, version, messages, settings, note)
                   SELECT $1, COALESCE(max(version), 0) + 1, $2::jsonb, $3::jsonb, $4 FROM prompt_versions WHERE prompt = $1
                   RETURNING version""",
                name, json.dumps(messages, ensure_ascii=False), json.dumps(settings or {}), note)

    async def promote(self, name: str, version: int) -> int | None:
        """Makes a version live (an older one is a rollback). Returns the previous live version."""
        async with self.pool.acquire() as db, db.transaction():
            row = await db.fetchrow("SELECT live_version FROM prompts WHERE name = $1 FOR UPDATE", name)
            if row is None or not await db.fetchval(
                    "SELECT 1 FROM prompt_versions WHERE prompt = $1 AND version = $2", name, version):
                raise PromptError(f"There is no version {version} of prompt '{name}'.")
            await db.execute("UPDATE prompts SET live_version = $2 WHERE name = $1", name, version)
        self._live.pop(name, None)
        return row["live_version"]


async def apply_prompt(registry: PromptRegistry, body: dict) -> PromptVersion | None:
    """Replaces body["prompt"] by the rendered messages. Changes `body` in place."""
    if (ref := body.pop("prompt", None)) is None:
        return None
    if isinstance(ref, str):
        ref = {"id": ref}
    values, version = (ref.get("variables") or {}, ref.get("version")) if isinstance(ref, dict) else (None, None)
    if not isinstance(values, dict) or not isinstance(ref.get("id"), str):
        raise PromptError('prompt must look like {"id": "name", "version": 2, "variables": {...}}.')
    if version is not None:
        if isinstance(version, bool) or not str(version).isdecimal() or int(version) > 2**31 - 1:
            raise PromptError("prompt.version must be a number.")
        version = int(version)
    found = await registry.get(ref["id"], version)
    body["messages"] = found.render(values) + (body.get("messages") or [])
    for key, value in found.settings.items():
        if key == "model" and body.get("model") == "auto":
            body["model"] = value
        body.setdefault(key, value)
    return found
