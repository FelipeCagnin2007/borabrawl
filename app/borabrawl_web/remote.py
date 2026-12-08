"""Private Tailscale Serve ingress for the loopback dashboard."""

import asyncio
import os
import re

from aiohttp import ClientError, ClientSession, ClientTimeout, WSMsgType, web
from yarl import URL

DASHBOARD = "http://127.0.0.1:8765"
LISTENER = "127.0.0.1:8766"
REQUEST_HEADERS = {"Accept", "Content-Type", "If-None-Match", "If-Modified-Since", "If-Range", "Range"}
RESPONSE_HEADERS = {
    "Accept-Ranges", "Cache-Control", "Content-Disposition", "Content-Range", "Content-Type", "ETag",
    "Last-Modified", "Location", "Referrer-Policy", "Content-Security-Policy",
    "Cross-Origin-Resource-Policy", "X-Content-Type-Options",
}


async def relay(source, target):
    async for message in source:
        if message.type == WSMsgType.TEXT:
            await target.send_str(message.data)
        elif message.type == WSMsgType.BINARY:
            await target.send_bytes(message.data)
        elif message.type == WSMsgType.ERROR:
            break


def application(host, login):
    if not re.fullmatch(r"[a-z0-9-]+\.[a-z0-9-]+\.ts\.net", host) or not login:
        raise ValueError("Configure o domínio e o titular do Tailscale.")
    origin = f"https://{host}"

    async def connect(app):
        async with ClientSession(timeout=ClientTimeout(total=35, sock_connect=4)) as client:
            app["client"] = client
            yield

    async def proxy(request):
        # Serve sanitizes this header and the ingress itself listens only on loopback.
        if (request.host not in {host, LISTENER} or
                request.headers.getall("Tailscale-User-Login", []) != [login]):
            raise web.HTTPForbidden()
        upgrade = request.path == "/ws"
        if (upgrade or request.method not in {"GET", "HEAD"}) and request.headers.get("Origin") != origin:
            raise web.HTTPForbidden()
        client = request.app["client"]
        upstream = URL(DASHBOARD + request.rel_url.raw_path_qs, encoded=True)
        headers = {name: request.headers[name] for name in REQUEST_HEADERS if name in request.headers}
        if "Origin" in request.headers:
            headers["Origin"] = DASHBOARD
        try:
            if upgrade:
                async with client.ws_connect(upstream, headers=headers) as remote:
                    local = web.WebSocketResponse()
                    await local.prepare(request)
                    tasks = [asyncio.create_task(relay(local, remote)), asyncio.create_task(relay(remote, local))]
                    try:
                        await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                    finally:
                        for task in tasks:
                            task.cancel()
                        await asyncio.gather(*tasks, return_exceptions=True)
                        await local.close()
                    return local
            body = await request.read() if request.can_read_body else None
            async with client.request(request.method, upstream, headers=headers, data=body,
                                      allow_redirects=False) as reply:
                forwarded = {name: reply.headers[name] for name in RESPONSE_HEADERS if name in reply.headers}
                if policy := forwarded.get("Content-Security-Policy"):
                    forwarded["Content-Security-Policy"] = policy.replace("ws://127.0.0.1:8765", f"wss://{host}")
                return web.Response(status=reply.status, headers=forwarded, body=await reply.read())
        except (ClientError, TimeoutError):
            raise web.HTTPBadGateway(text="Painel BoraBrawl indisponível no Ubuntu.")

    app = web.Application(client_max_size=128 * 1024)
    app.cleanup_ctx.append(connect)
    app.router.add_route("*", "/{path:.*}", proxy)
    return app


if __name__ == "__main__":
    web.run_app(application(os.environ["BORABRAWL_TAILSCALE_HOST"], os.environ["BORABRAWL_TAILSCALE_LOGIN"]),
                host="127.0.0.1", port=8766, access_log=None, print=None)
