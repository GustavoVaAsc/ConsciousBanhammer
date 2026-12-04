import asyncio

import pytest
from starlette.types import Message, Scope

from banhammer.annotation.origin_guard import OriginGuard


async def downstream(scope: Scope, receive, send) -> None:
    await send({"type": "http.response.start", "status": 200, "headers": []})
    await send({"type": "http.response.body", "body": b"ok"})


def call(origin: str | None, host: str | None, scope_type: str = "http") -> list[Message]:
    headers = []
    if origin is not None:
        headers.append((b"origin", origin.encode()))
    if host is not None:
        headers.append((b"host", host.encode()))
    sent: list[Message] = []

    async def receive() -> Message:
        return {"type": "http.request"}

    async def send(message: Message) -> None:
        sent.append(message)

    asyncio.run(OriginGuard(downstream)({"type": scope_type, "headers": headers}, receive, send))
    return sent


def status(sent: list[Message]) -> int:
    return sent[0]["status"]


@pytest.mark.parametrize(
    ("origin", "host"),
    [
        (None, "localhost:7860"),
        (None, None),
        ("http://localhost:7860", "localhost:7860"),
        ("http://127.0.0.1:7861", "127.0.0.1:7861"),
        ("http://LOCALHOST:7860", "localhost:7860"),
    ],
)
def test_no_origin_or_the_requests_own_origin_passes(origin: str | None, host: str | None) -> None:
    assert status(call(origin, host)) == 200


@pytest.mark.parametrize(
    ("origin", "host"),
    [
        ("http://localhost:3000", "localhost:7860"),
        ("http://127.0.0.1:7860", "localhost:7860"),
        ("https://localhost:7860", "localhost:7860"),
        ("https://evil.example", "localhost:7860"),
        ("http://localhost.evil.example:7860", "localhost:7860"),
        ("http://localhost", "localhost:7860"),
        ("null", "localhost:7860"),
        ("http://localhost:7860", None),
    ],
)
def test_any_other_origin_gets_403_and_never_reaches_the_app(origin: str, host: str | None) -> None:
    sent = call(origin, host)
    assert status(sent) == 403
    assert b"ok" not in b"".join(message.get("body", b"") for message in sent)


def test_lifespan_scopes_are_not_inspected() -> None:
    async def lifespan(scope: Scope, receive, send) -> None:
        await send({"type": "lifespan.startup.complete"})

    sent: list[Message] = []

    async def send(message: Message) -> None:
        sent.append(message)

    async def receive() -> Message:
        return {"type": "lifespan.startup"}

    asyncio.run(OriginGuard(lifespan)({"type": "lifespan"}, receive, send))
    assert sent == [{"type": "lifespan.startup.complete"}]
