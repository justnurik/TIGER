"""Unified CLI entrypoint for all tigerrec workflows (data, models, training, eval)."""
import argparse


def build_parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="python -m tigerrec.cli")
    sub = root.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prep-amazon")
    p.add_argument("--category", default="Beauty")
    p.add_argument("--out", default="data/beauty")

    p = sub.add_parser("embed")
    p.add_argument("--data", default="data/beauty")
    p.add_argument("--model", default="sentence-transformers/sentence-t5-base")

    p = sub.add_parser("baselines")
    p.add_argument("--data", default="data/beauty")
    p.add_argument("--split", default="loo")

    p = sub.add_parser("sasrec")
    p.add_argument("--data", default="data/beauty")
    p.add_argument("--split", default="loo")
    p.add_argument("--name", default="sasrec")
    p.add_argument("--text", action="store_true")
    p.add_argument("--n_neg", type=int, default=0)
    p.add_argument("--d", type=int, default=64)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--heads", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--max_len", type=int, default=20)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=0.01)
    p.add_argument("--bs", type=int, default=256)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--seed", type=int, default=0)

    p = sub.add_parser("tokenize")
    p.add_argument("--data", default="data/beauty")
    p.add_argument("--split", default="loo")
    p.add_argument("--method", choices=["rqvae", "rqkmeans", "random"], default="rqvae")
    p.add_argument("--collab", default=None)
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--collision", choices=["arbitrary", "pop"], default="arbitrary")
    p.add_argument("--from_codes", default=None)
    p.add_argument("--levels", type=int, default=3)
    p.add_argument("--k", type=int, default=256)
    p.add_argument("--epochs", type=int, default=3000)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--opt", choices=["adamw", "adagrad"], default="adamw")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)

    p = sub.add_parser("tiger")
    p.add_argument("--data", default="data/beauty")
    p.add_argument("--split", default="loo")
    p.add_argument("--sids", required=True)
    p.add_argument("--name", default="tiger")
    p.add_argument("--d", type=int, default=128)
    p.add_argument("--d_kv", type=int, default=64)
    p.add_argument("--d_ff", type=int, default=1024)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--heads", type=int, default=6)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--max_len", type=int, default=20)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=0.01)
    p.add_argument("--opt", choices=["adamw", "adafactor"], default="adamw")
    p.add_argument("--warmup", type=int, default=1000)
    p.add_argument("--decay_from", type=int, default=10000)
    p.add_argument("--bs", type=int, default=256)
    p.add_argument("--steps", type=int, default=200000)
    p.add_argument("--eval_every", type=int, default=5000)
    p.add_argument("--val_users", type=int, default=5000)
    p.add_argument("--val_beam", type=int, default=20)
    p.add_argument("--beam", type=int, default=50)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)

    p = sub.add_parser("tiger-dec")
    p.add_argument("--data", default="data/beauty")
    p.add_argument("--split", default="loo")
    p.add_argument("--sids", required=True)
    p.add_argument("--name", default="tiger_h5_dec")
    p.add_argument("--d", type=int, default=256)
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--max_len", type=int, default=20)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=0.01)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--decay_from", type=int, default=5000)
    p.add_argument("--bs", type=int, default=256)
    p.add_argument("--steps", type=int, default=60000)
    p.add_argument("--eval_every", type=int, default=2000)
    p.add_argument("--val_users", type=int, default=5000)
    p.add_argument("--val_beam", type=int, default=20)
    p.add_argument("--beam", type=int, default=50)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)

    p = sub.add_parser("bench")
    p.add_argument("--items", type=int, nargs="+", default=[12101, 207600, 934057])
    p.add_argument("--bs", type=int, default=256)
    p.add_argument("--len", type=int, default=20)
    p.add_argument("--d", type=int, default=64)
    p.add_argument("--n_neg", type=int, default=4096)
    p.add_argument("--beam", type=int, default=50)
    p.add_argument("--reps", type=int, default=10)
    p.add_argument("--out", default="results/scale.json")

    p = sub.add_parser("yambda")
    p.add_argument("stage", choices=["prep", "baselines", "sasrec", "tiger", "all"])
    p.add_argument("--raw", default="data/yambda")
    p.add_argument("--data", default="data/yambda_proc")
    p.add_argument("--opt", default="adamw", choices=["adamw", "adafactor"])
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=0.01)
    p.add_argument("--warmup", type=int, default=1000)
    p.add_argument("--decay_from", type=int, default=10000)
    p.add_argument("--tok", default="rqkmeans", choices=["rqkmeans", "rqvae"])
    p.add_argument("--tok_epochs", type=int, default=500)
    p.add_argument("--steps", type=int, default=50000)
    p.add_argument("--name", default="yambda_tiger")

    p = sub.add_parser("table")
    p.add_argument("split", nargs="?", default="loo")
    p.add_argument("--folder", default="results")

    p = sub.add_parser("compare")
    p.add_argument("split", nargs="?", default="loo")
    p.add_argument("--folder", default="results")
    p.add_argument("--boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)

    p = sub.add_parser("inspect")
    p.add_argument("--data", default="data/beauty")
    p.add_argument("--sids", default=None)
    p.add_argument("--seed", type=int, default=0)
    return root


def main() -> None:
    args = build_parser().parse_args()
    cmd = args.cmd
    kwargs = {k: v for k, v in vars(args).items() if k != "cmd"}

    if cmd == "prep-amazon":
        from .data.amazon import load, prepare_amazon

        prepare_amazon(args.category, args.out)
        for kind in ("loo", "temporal"):
            s = load(args.out, kind)
            print(kind, "train users", len(s.train), "val", len(s.val.users), "test", len(s.test.users), s.info)
    elif cmd == "embed":
        from .data.amazon import encode_texts

        print(encode_texts(args.data, args.model))
    elif cmd == "baselines":
        from .data.amazon import load
        from .eval.metrics import report
        from .models.baselines import markov, popularity

        s = load(args.data, args.split)
        for name, fn in (("pop", popularity), ("markov", markov)):
            report(f"{args.split}_{name}", fn(s, s.test), s.test, s.item_counts())
    elif cmd == "sasrec":
        from .train.sasrec import SASRecConfig, run_sasrec

        run_sasrec(SASRecConfig(**kwargs))
    elif cmd == "tokenize":
        from .train.tiger import TokenizerConfig, run_tokenizer

        run_tokenizer(TokenizerConfig(**kwargs))
    elif cmd == "tiger":
        from .train.tiger import TigerConfig, run_tiger

        run_tiger(TigerConfig(**kwargs))
    elif cmd == "tiger-dec":
        from .train.tiger import TigerDecConfig, run_tiger_dec

        run_tiger_dec(TigerDecConfig(**kwargs))
    elif cmd == "bench":
        from .eval.scale_bench import run_scale_bench

        run_scale_bench(args.items, args.bs, args.len, args.d, args.n_neg, args.beam, args.reps, args.out)
    elif cmd == "yambda":
        if args.stage in ("prep", "all"):
            from .data.yambda import prep_yambda

            prep_yambda(args.raw, args.data)
        if args.stage in ("baselines", "all"):
            from .train.yambda import run_yambda_baselines

            run_yambda_baselines(args.data)
        if args.stage in ("sasrec", "all"):
            from .train.yambda import run_yambda_sasrec

            run_yambda_sasrec(args.data)
        if args.stage in ("tiger", "all"):
            from .train.yambda import run_yambda_tiger

            run_yambda_tiger(
                args.data,
                steps=args.steps,
                opt=args.opt,
                lr=args.lr,
                wd=args.wd,
                warmup=args.warmup,
                decay_from=args.decay_from,
                tok=args.tok,
                tok_epochs=args.tok_epochs,
                name=args.name,
            )
    elif cmd == "table":
        from .eval.table import print_table

        print_table(args.split, args.folder)
    elif cmd == "compare":
        from .eval.compare import compare_split

        compare_split(args.split, args.folder, args.boot, args.seed)
    elif cmd == "inspect":
        from .eval.inspect import inspect_codes, inspect_data

        inspect_data(args.data, args.seed)
        if args.sids:
            inspect_codes(args.data, args.sids, seed=args.seed)


if __name__ == "__main__":
    main()
