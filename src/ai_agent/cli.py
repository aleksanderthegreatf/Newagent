import os
import sys
from pathlib import Path

from .factory import _load_env_file, build_agent_from_env

DEFAULT_ENV = """AGENT_PROVIDER=groq
AGENT_MODEL=openai/gpt-oss-20b
AGENT_API_KEY=
"""


def _ensure_api_key():
    _load_env_file()
    if os.environ.get("AGENT_API_KEY"):
        return
    for candidate in [Path.cwd() / ".env",
                      Path(__file__).resolve().parents[2] / ".env"]:
        if candidate.is_file():
            env_path = candidate
            break
    else:
        env_path = Path.cwd() / ".env"
    key = input("Enter your API key (saved locally to .env, never committed): ").strip()
    if not key:
        sys.exit("No key entered. Run again to set it up.")
    if env_path.is_file():
        lines = env_path.read_text(encoding="utf-8").splitlines()
        replaced = False
        out = []
        for line in lines:
            if line.startswith("AGENT_API_KEY="):
                out.append("AGENT_API_KEY=" + key)
                replaced = True
            else:
                out.append(line)
        if not replaced:
            out.append("AGENT_API_KEY=" + key)
        env_path.write_text("\n".join(out) + "\n", encoding="utf-8")
    else:
        env_path.write_text(DEFAULT_ENV.replace("AGENT_API_KEY=\n",
                                                f"AGENT_API_KEY={key}\n"),
                            encoding="utf-8")
    os.environ["AGENT_API_KEY"] = key


def main():
    _ensure_api_key()
    agent = build_agent_from_env()
    print("AI agent ready. Type your request, or 'exit' to quit.")
    while True:
        try:
            user_input = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit"):
            break
        try:
            print(f"agent> {agent.run(user_input)}")
        except Exception as exc:
            print(f"agent> error: {exc}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
