from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rlpe.llm_backends import (
    FallbackHandler,
    build_anthropic_compat_backend,
    cli_fallback_prompt,
    normalize_fallback_action,
)
from rlpe.llm_postprocess import (
    LLMRuntime,
    batch_llm_postprocess_rows,
    load_llamacpp_llm,
    load_local_model,
    load_ollama_llm,
)


def load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def save_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Apply LLM postprocess to RLPE rows.")
    parser.add_argument("--input-jsonl", type=Path, required=True)
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument(
        "--backend",
        type=str,
        default="llamacpp",
        choices=[
            "transformers",
            "ollama",
            "llamacpp",
            "llama.cpp",
            "llama_cpp",
            "anthropic",
            "minimax",
        ],
    )
    parser.add_argument("--model-path", type=str, default=None)
    parser.add_argument("--llama-model", type=str, default=None)
    parser.add_argument("--llama-host", type=str, default="http://127.0.0.1:8080")
    parser.add_argument("--ollama-model", type=str, default=None)
    parser.add_argument("--ollama-host", type=str, default="http://127.0.0.1:11434")
    parser.add_argument("--conf-threshold", type=float, default=0.70)
    parser.add_argument("--prompt-lang", type=str, default="zh", choices=["zh", "en"])
    parser.add_argument("--use-4bit", action="store_true")
    parser.add_argument("--no-bfloat16", action="store_true")
    parser.add_argument("--timeout-sec", type=int, default=120)
    # LLM LLM API arguments
    parser.add_argument("--llm-api-key", type=str, default=None)
    parser.add_argument("--llm-base-url", type=str, default=None)
    parser.add_argument("--llm-model", type=str, default=None)
    parser.add_argument("--llm-max-concurrent", type=int, default=8)
    parser.add_argument("--llm-max-retries", type=int, default=3)
    parser.add_argument("--llm-thinking-budget", type=int, default=1024)
    parser.add_argument("--llm-no-thinking", action="store_true")
    parser.add_argument(
        "--llm-interactive", action="store_true", help="Prompt user (CLI) on API errors"
    )
    parser.add_argument(
        "--llm-fallback-default",
        type=normalize_fallback_action,
        default="rules",
        choices=["llm", "rules", "stop", "retry"],
    )
    args = parser.parse_args()

    rows = load_jsonl(args.input_jsonl)
    if args.backend in {"anthropic", "minimax", "MiniMax"}:
        mini_extra = {
            "llm_api_key": args.llm_api_key,
            "llm_base_url": args.llm_base_url,
            "llm_model": args.llm_model,
            "llm_max_concurrent": args.llm_max_concurrent,
            "llm_max_retries": args.llm_max_retries,
            "llm_thinking_budget_tokens": args.llm_thinking_budget,
            "llm_enable_thinking": not args.llm_no_thinking,
        }
        mini_backend = build_anthropic_compat_backend(mini_extra)
        # Build the handler for cost reporting; the actual fallback decision
        # in this batch script is made by inspecting the result rows below.
        _handler = FallbackHandler(default_action=args.llm_fallback_default)
        if args.llm_interactive:
            _handler.on_error = cli_fallback_prompt
        runtime = LLMRuntime(backend=mini_backend, backend_name="anthropic")
    elif args.backend in {"llamacpp", "llama.cpp", "llama_cpp"}:
        runtime = load_llamacpp_llm(
            host=args.llama_host,
            model_name=args.llama_model or args.model_path or args.ollama_model,
            timeout_sec=args.timeout_sec,
        )
    elif args.backend == "ollama":
        _ollama_model = args.ollama_model or args.model_path or ""
        if not _ollama_model:
            raise ValueError(
                "--ollama-model is required when backend=ollama (the tag of a locally pulled model)"
            )
        runtime = load_ollama_llm(
            model_name=_ollama_model,
            host=args.ollama_host,
            timeout_sec=args.timeout_sec,
        )
    else:
        if not args.model_path:
            raise ValueError("--model-path is required when backend=transformers")
        runtime = load_local_model(
            model_path=args.model_path,
            use_4bit=args.use_4bit,
            bfloat16=not args.no_bfloat16,
            device_map="auto",
        )
    enhanced = batch_llm_postprocess_rows(
        runtime=runtime,
        rows=rows,
        conf_threshold=args.conf_threshold,
        prompt_lang=args.prompt_lang,
    )

    # ----- LLM fallback detection (batch path) -----
    # batch_llm_postprocess_rows does NOT raise on API errors; it marks the
    # row with llm_error / llm_fallback. Here we surface them and (if
    # --LLM-interactive) ask the user what to do.
    if args.backend in {"anthropic", "minimax", "MiniMax"} and args.llm_interactive:
        err_rows = [r for r in enhanced if r.get("llm_error") or r.get("llm_fallback")]
        if err_rows:
            first = err_rows[0]
            err_info = {
                "error": first.get("llm_error", "unknown"),
                "error_type": first.get("llm_error_type", "LLMAPIError"),
                "context": f"batch rows_with_errors={len(err_rows)} of {len(enhanced)}",
            }
            try:
                action = cli_fallback_prompt(err_info)
            except Exception:
                action = args.llm_fallback_default
            print(f"[LLM fallback] action={action} for {len(err_rows)} failed rows")
            if action == "stop":
                save_jsonl(args.output_jsonl, enhanced)  # persist what we have
                print("STOP requested; partial output saved.")
                return 2

    save_jsonl(args.output_jsonl, enhanced)
    print(f"done input={len(rows)} output={len(enhanced)}")
    # LLM usage summary (token accounting only — F17 removed costs)
    try:
        mini_b = getattr(runtime.backend, "cost_summary", None)
        if callable(mini_b):
            summary = mini_b()
            print(
                f"LLM usage: calls={summary['calls']} errors={summary['errors']} "
                f"in_tok={summary['input_tokens']} out_tok={summary['output_tokens']}"
            )
    except Exception:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
