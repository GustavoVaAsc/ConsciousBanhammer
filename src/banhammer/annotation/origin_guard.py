"""An ASGI middleware that refuses a request whose `Origin` is not the page's own origin."""

from urllib.parse import urlsplit

from starlette.datastructures import Headers
from starlette.responses import PlainTextResponse
from starlette.types import ASGIApp, Receive, Scope, Send

FORBIDDEN_STATUS = 403
OWN_SCHEME = "http"


class OriginGuard:
    """Answers 403 when a request carries an `Origin` that is not its own address.

    The app is served over plain `http`, so an `Origin` is accepted only when its scheme is
    `http` and its host and port equal the request's `Host` header. A page of another site, or
    another local server on another port, sends its own `Origin` with every cross-site request
    and is stopped. A request without an `Origin` (a plain navigation, curl) passes; the `Host`
    check and the login cover those.
    """

    def __init__(self, app: ASGIApp) -> None:
        """Take the app to protect."""
        self._app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Refuse a foreign origin; pass everything else on."""
        if scope["type"] in {"http", "websocket"} and not self._is_own_origin(scope):
            response = PlainTextResponse("Foreign origin", status_code=FORBIDDEN_STATUS)
            await response(scope, receive, send)
            return
        await self._app(scope, receive, send)

    @staticmethod
    def _is_own_origin(scope: Scope) -> bool:
        headers = Headers(scope=scope)
        origin = headers.get("origin")
        if origin is None:
            return True
        parts = urlsplit(origin)
        host = headers.get("host", "")
        return parts.scheme == OWN_SCHEME and parts.netloc.lower() == host.lower()
