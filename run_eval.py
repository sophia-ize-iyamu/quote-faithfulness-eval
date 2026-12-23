"""Run the quote faithfulness evaluation against a local Ollama model.

Usage:
    python run_eval.py --model ollama/qwen2.5:3b-instruct --log-dir logs
"""
import argparse
import time

from inspect_ai import eval as inspect_eval

from quote_faithfulness import quote_faithfulness


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ollama/qwen2.5:3b-instruct")
    ap.add_argument("--log-dir", default="logs")
    ap.add_argument("--max-connections", type=int, default=1)
    args = ap.parse_args()
    t0 = time.time()
    logs = inspect_eval(quote_faithfulness(), model=args.model, log_dir=args.log_dir,
                        max_connections=args.max_connections, display="none")
    print(f"{args.model}: status={logs[0].status}, samples={len(logs[0].samples or [])}, "
          f"minutes={(time.time() - t0) / 60:.1f}, log={logs[0].location}")


if __name__ == "__main__":
    main()
