import argparse
import hmac
import json
import os
import secrets
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .cli import _load_model
from .local_agent import LocalSearchAgent

KEY_FILE = Path(".api_key")
DEFAULT_PORT = 8000


def load_key():
    key = os.environ.get("AGENT_API_KEY")
    if key:
        return key.strip()
    if KEY_FILE.is_file():
        if KEY_FILE.stat().st_mode & 0o077:
            KEY_FILE.chmod(0o600)
        return KEY_FILE.read_text(encoding="utf-8").strip()
    return None


def generate_key():
    key = "ak_" + secrets.token_hex(24)
    KEY_FILE.write_text(key + "\n", encoding="utf-8")
    KEY_FILE.chmod(0o600)
    return key


class ApiHandler(BaseHTTPRequestHandler):
    server_version = "AIAgent/1.0"

    def _send_json(self, status, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _authorized(self):
        expected = getattr(self.server, "api_key", None)
        if not expected:
            return False
        provided = self.headers.get("X-API-Key", "")
        auth = self.headers.get("Authorization", "")
        if auth.startswith("Bearer "):
            provided = auth[len("Bearer "):]
        return hmac.compare_digest(provided, expected)

    def do_GET(self):
        if self.path == "/health":
            self._send_json(200, {"status": "ok"})
        else:
            self._send_json(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/chat":
            self._send_json(404, {"error": "not found"})
            return
        if not self._authorized():
            self._send_json(401, {"error": "invalid or missing API key"})
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(length) or b"{}")
            message = str(payload.get("message", "")).strip()
            if not message:
                self._send_json(400, {"error": "empty message"})
                return
            answer = self.server.agent.run(message)
            self._send_json(200, {"response": answer})
        except Exception as exc:
            self._send_json(500, {"error": str(exc)})

    def log_message(self, fmt, *args):
        pass


def create_server(agent, api_key, host="127.0.0.1", port=DEFAULT_PORT):
    server = ThreadingHTTPServer((host, port), ApiHandler)
    server.agent = agent
    server.api_key = api_key
    return server


def cmd_start(args):
    api_key = load_key()
    if not api_key:
        print("No API key found. Run: ai-api keygen")
        return 1
    model, tokenizer = _load_model()
    agent = LocalSearchAgent(model, tokenizer)
    server = create_server(agent, api_key, port=args.port)
    host, port = server.server_address[:2]
    print(f"AI agent API active at http://{host}:{port}")
    print(f"Send POST /chat with header X-API-Key. Ctrl-C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nAPI stopped.")
    return 0


def cmd_key(_args):
    key = load_key()
    if not key:
        print("No API key yet. Run: ai-api keygen")
        return 1
    print(key)
    return 0


def cmd_keygen(_args):
    print(generate_key())
    print(f"saved to {KEY_FILE} (git-ignored). Rotate anytime with ai-api keygen.")
    return 0


def main():
    parser = argparse.ArgumentParser(
        prog="ai-api", description="Run the AI agent as an authenticated API")
    sub = parser.add_subparsers(dest="command", required=True)
    start = sub.add_parser("start", help="start the API server")
    start.add_argument("--port", type=int, default=DEFAULT_PORT)
    sub.add_parser("key", help="print the current API key")
    sub.add_parser("keygen", help="generate a new API key (rotates the old one)")
    args = parser.parse_args()
    if args.command == "start":
        return cmd_start(args)
    if args.command == "key":
        return cmd_key(args)
    return cmd_keygen(args)


if __name__ == "__main__":
    raise SystemExit(main())
