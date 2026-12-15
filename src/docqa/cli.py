"""Command line interface: `docqa ask | serve | eval`."""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

from .config import Config


def _config(args: argparse.Namespace) -> Config:
    config = Config.from_env()
    if getattr(args, "docs", None):
        config = replace(config, docs_dir=Path(args.docs))
    return config


def _cmd_ask(args: argparse.Namespace) -> int:
    from .pipeline import RagPipeline

    pipeline = RagPipeline.from_config(_config(args))
    answer = pipeline.ask(args.question, args.top_k)
    print(answer.text)
    if answer.warning:
        print(f"\n(warning: {answer.warning})", file=sys.stderr)
    if answer.sources:
        print(f"\nSources (answer mode: {answer.mode}):")
        for s in answer.sources:
            where = f"{s.doc} / {s.section}" + (f" / p.{s.page}" if s.page else "")
            print(f"  [{s.n}] {where}  (score {s.score})")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from .api import create_app
    from .pipeline import RagPipeline

    pipeline = RagPipeline.from_config(_config(args))
    uvicorn.run(create_app(pipeline), host=args.host, port=args.port)
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    from .evaluation import format_table, load_questions, run_variants

    questions = load_questions(Path(args.questions))
    results = run_variants(_config(args), questions)
    print(f"{len(questions)} labelled questions\n")
    print(format_table(results))
    for variant, metrics in results:
        if metrics.misses:
            print(f"\nNot in top 3 for '{variant.name}':")
            for question in metrics.misses:
                print(f"  - {question}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="docqa", description="Question answering over your documents.")
    sub = parser.add_subparsers(dest="command", required=True)

    ask = sub.add_parser("ask", help="ask a single question")
    ask.add_argument("question")
    ask.add_argument("--docs", help="documents directory (default: data/docs)")
    ask.add_argument("--top-k", type=int, default=None)
    ask.set_defaults(func=_cmd_ask)

    serve = sub.add_parser("serve", help="start the web UI and API")
    serve.add_argument("--docs", help="documents directory (default: data/docs)")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.set_defaults(func=_cmd_serve)

    evaluate = sub.add_parser("eval", help="compare retrievers on a labelled question set")
    evaluate.add_argument("--docs", help="documents directory (default: data/docs)")
    evaluate.add_argument("--questions", default="eval/questions.json")
    evaluate.set_defaults(func=_cmd_eval)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
