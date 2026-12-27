import argparse
from pathlib import Path

import numpy as np

from .network import Config, Transformer
from .optim import Adam, sample_batch
from .tokenizer import CharTokenizer


def save_optimizer_state(path, optimizer):
    arrays = {"t": np.array(optimizer.t)}
    for k in optimizer.m:
        arrays["m::" + k] = optimizer.m[k]
        arrays["v::" + k] = optimizer.v[k]
    np.savez_compressed(str(path) + ".adam.npz", **arrays)


def load_optimizer_state(path, optimizer):
    state_path = Path(str(path) + ".adam.npz")
    if not state_path.exists():
        return False
    with np.load(state_path) as z:
        if "t" in z.files:
            optimizer.t = int(z["t"])
        for k in optimizer.m:
            optimizer.m[k] = z["m::" + k].astype(optimizer.m[k].dtype)
            optimizer.v[k] = z["v::" + k].astype(optimizer.v[k].dtype)
    return True


def train(corpus_path, out_path, steps=2000, d_model=64, n_layers=2,
          n_heads=2, context=None, batch_size=32, lr=3e-3, seed=0,
          log_every=100, init_from=None, vocab_from=None, use_pos=False):
    default_context = 512
    rng = np.random.default_rng(seed)
    paths = corpus_path if isinstance(corpus_path, (list, tuple)) else [corpus_path]
    text = "\n".join(Path(p).read_text(encoding="utf-8") for p in paths)
    tokenizer = None
    model = None
    config = None
    if init_from:
        model, tokenizer = Transformer.load(init_from)
        config = model.config
        if context:
            config.context = context
        print(f"resumed weights and tokenizer from {init_from}")
    else:
        context = context or default_context
        vocab_text = Path(vocab_from).read_text(encoding="utf-8") if vocab_from else text
        tokenizer = CharTokenizer.from_text(vocab_text)
        config = Config(
            vocab_size=len(tokenizer), d_model=d_model, n_layers=n_layers,
            n_heads=n_heads, context=context, use_pos=use_pos,
        )
        model = Transformer(config, rng=rng)
    ids = np.array(tokenizer.encode(text), dtype=np.int64)
    context = config.context
    optimizer = Adam(model.params, lr=lr)
    if init_from and load_optimizer_state(init_from, optimizer):
        print("loaded adam momentum state from previous run")
    elif init_from:
        print("no adam state found - starting moments fresh")
    for step in range(1, steps + 1):
        x, y = sample_batch(ids, context, batch_size, rng)
        loss, grads = model.loss_and_grads(x, y)
        optimizer.step(model.params, grads)
        if step % log_every == 0 or step == 1:
            print(f"step {step:5d}  loss {loss:.4f}")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    model.save(out_path, tokenizer)
    save_optimizer_state(out_path, optimizer)
    print(f"saved checkpoint to {out_path}")
    return model, tokenizer


def main():
    parser = argparse.ArgumentParser(
        description="Train the from-scratch character model")
    parser.add_argument("--corpus", nargs="+", default=["corpus/corpus.txt"])
    parser.add_argument("--out", default="checkpoints/model_v2")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=2)
    parser.add_argument("--context", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--init-from", default=None)
    parser.add_argument("--vocab-from", default=None)
    parser.add_argument("--use-pos", action="store_true",
                        help="add learned positional embeddings (fresh models)")
    args = parser.parse_args()
    train(args.corpus, args.out, steps=args.steps, d_model=args.d_model,
          n_layers=args.layers, n_heads=args.heads, context=args.context,
          batch_size=args.batch_size, lr=args.lr, seed=args.seed,
          log_every=args.log_every, init_from=args.init_from,
          vocab_from=args.vocab_from, use_pos=args.use_pos)


if __name__ == "__main__":
    main()
