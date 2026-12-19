import sys
from pathlib import Path

from .local_agent import LocalSearchAgent
from .local_model import Transformer


def _load_model():
    candidates = [
        Path.cwd() / "checkpoints" / "model_v2",
        Path(__file__).resolve().parents[2] / "checkpoints" / "model_v2",
    ]
    for path in candidates:
        if (path.parent / (path.name + ".json")).is_file():
            return Transformer.load(str(path), context=8000)
    sys.exit("No trained model found in checkpoints/. Run training first.")


def main():
    model, tokenizer = _load_model()
    agent = LocalSearchAgent(model, tokenizer)
    print("AI agent ready (local model + web search). "
          "Type your request, or 'exit' to quit.")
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
