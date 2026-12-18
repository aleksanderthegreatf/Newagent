import sys

from .factory import build_agent_from_env


def main():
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
