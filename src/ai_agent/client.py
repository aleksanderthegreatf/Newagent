import argparse
import json
import urllib.request

from .api import DEFAULT_PORT, load_key


def ask(message, url=None, api_key=None, timeout=120):
    key = api_key or load_key()
    if not key:
        raise SystemExit("No API key found. Run: ai-api keygen")
    target = url or f"http://127.0.0.1:{DEFAULT_PORT}/chat"
    request = urllib.request.Request(
        target,
        data=json.dumps({"message": message}).encode("utf-8"),
        headers={"Content-Type": "application/json", "X-API-Key": key},
        method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read())
    except Exception as exc:
        raise SystemExit(
            f"request to {target} failed: {exc} — is 'ai-api start' running?")
    return payload.get("response", "")


def main():
    parser = argparse.ArgumentParser(
        prog="agent-ask",
        description="Send one message to your running AI agent API")
    parser.add_argument("message", help="the message to send")
    parser.add_argument("--url", default=None,
                        help="API endpoint (default: local ai-api server)")
    parser.add_argument("--key", default=None,
                        help="API key (default: .api_key or AGENT_API_KEY)")
    args = parser.parse_args()
    print(ask(args.message, args.url, args.key))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
