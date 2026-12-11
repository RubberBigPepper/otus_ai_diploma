"""Forward OpenAI-compatible chat requests to Ollama and record real token usage."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from threading import Lock
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=11500)
    parser.add_argument("--upstream", default="http://127.0.0.1:11434/v1")
    parser.add_argument("--log", type=Path, default=Path("logs/token-proxy.jsonl"))
    args = parser.parse_args()
    args.log.parent.mkdir(parents=True, exist_ok=True)
    lock = Lock()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path != "/v1/chat/completions":
                return self.send_error(404)
            length = self.headers.get("Content-Length", "")
            if not length.isascii() or not length.isdecimal() or int(length) > 2_000_000:
                return self.send_error(400, "Invalid Content-Length")
            body = self.rfile.read(int(length))
            try:
                data = json.loads(body)
                if not isinstance(data, dict) or data.get("stream"):
                    return self.send_error(400, "Expected a non-streaming chat request")
                request = Request(args.upstream.rstrip("/") + "/chat/completions", data=body,
                                  headers={"Content-Type": "application/json"}, method="POST")
                with urlopen(request, timeout=240) as response:
                    payload, status = response.read(), response.status
                reply = json.loads(payload)
                with lock, args.log.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps({"model": data.get("model"), "usage": reply.get("usage", {})}) + "\n")
            except HTTPError as error:
                payload, status = error.read(), error.code
            except (URLError, OSError, ValueError) as error:
                payload, status = json.dumps({"error": str(error)}).encode(), 502
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    with ThreadingHTTPServer((args.host, args.port), Handler) as server:
        print(f"Token proxy: http://{args.host}:{args.port}/v1", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
