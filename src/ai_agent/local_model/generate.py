import argparse
from pathlib import Path

import numpy as np

from .network import Transformer


MAX_NEW_TOKENS = 64


def generate(model, tokenizer, prompt, n_chars=MAX_NEW_TOKENS, temperature=0.8,
             top_k=20, rng=None):
    rng = rng if rng is not None else np.random.default_rng(0)
    n_chars = min(n_chars, MAX_NEW_TOKENS)
    context = model.config.context
    ids = tokenizer.encode(prompt) or tokenizer.encode("\n")
    ids = ids[-context:]
    out = list(ids)
    for _ in range(n_chars):
        window = np.array(out[-context:])[None, :]
        logits = model.forward(window)
        logits = logits[0, -1] / max(temperature, 1e-6)
        if top_k and top_k < len(logits):
            cutoff = np.sort(logits)[-top_k]
            logits = np.where(logits < cutoff, -1e9, logits)
        probs = np.exp(logits - logits.max())
        probs /= probs.sum()
        next_id = int(rng.choice(len(probs), p=probs))
        out.append(next_id)
    start = len(ids) if prompt else 1
    return tokenizer.decode(out[start:])


def main():
    parser = argparse.ArgumentParser(
        description="Generate text with the from-scratch model")
    parser.add_argument("--checkpoint", default="checkpoints/model_v2")
    parser.add_argument("--prompt", default="")
    parser.add_argument("--chars", type=int, default=MAX_NEW_TOKENS)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    model, tokenizer = Transformer.load(args.checkpoint)
    text = generate(model, tokenizer, args.prompt, n_chars=args.chars,
                    temperature=args.temperature, top_k=args.top_k,
                    rng=np.random.default_rng(args.seed))
    print(text)


if __name__ == "__main__":
    main()
