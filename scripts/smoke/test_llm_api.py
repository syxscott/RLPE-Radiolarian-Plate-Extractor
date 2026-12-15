"""LLM LLM API integration smoke test.

Usage:
    # 1. Set your key in .env or env var
    cp .env.example .env
    # edit .env, set ANTHROPIC_API_KEY

    # 2. Run
    python scripts/smoke/test_llm_api.py

    # Optional flags
    python scripts/smoke/test_llm_api.py --no-thinking        # disable thinking
    python scripts/smoke/test_llm_api.py --panel /path/to.png  # specific panel
    python scripts/smoke/test_llm_api.py --text-only          # skip image, just text
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rlpe.env_loader import load_env_file  # noqa: E402

# Load .env with the SHARED project-key precedence rules.
#
# 2026-12-14 (audit scripts P1-5): this block re-implemented
# rlpe.env_loader's override logic inline, and its private copy of the
# project key set had already drifted - MINIMAX_API_KEY was missing, so a
# key that nothing else sets silently failed to load here. One loader, one
# key set: rlpe.env_loader._RLPE_PROJECT_OVERRIDE_KEYS.
#
# Phase 6e NIT-2 is preserved: walk up from CWD first so the operator can
# override project-root keys by placing a .env in their CWD.
try:
    from dotenv import find_dotenv

    _cwd_env = find_dotenv(usecwd=True)
except Exception:
    _cwd_env = ""
if _cwd_env:
    load_env_file(_cwd_env)
load_env_file(ROOT / ".env")


def main() -> int:
    parser = argparse.ArgumentParser(description="Anthropic-compatible LLM API smoke test")
    parser.add_argument("--llm-api-key", type=str, default=None)
    parser.add_argument("--llm-base-url", type=str, default=None)
    parser.add_argument("--llm-model", type=str, default=None)
    parser.add_argument("--no-thinking", action="store_true")
    parser.add_argument("--thinking-budget", type=int, default=1024)
    parser.add_argument("--max-output-tokens", type=int, default=2048)
    parser.add_argument(
        "--panel",
        type=str,
        default=None,
        help="Path to a single panel PNG/JPG. If omitted, auto-discover under uploads/",
    )
    parser.add_argument("--text-only", action="store_true", help="Skip image, test text-only path")
    args = parser.parse_args()

    from rlpe.llm_backends import (
        AnthropicCompatBackend,
        resolve_llm_api_key,
        resolve_llm_base_url,
        resolve_llm_model,
    )

    api_key = args.llm_api_key or resolve_llm_api_key()
    if not api_key:
        print(
            "ERROR: no API key found (pass --llm-api-key, save one in the API "
            "settings, or set ANTHROPIC_API_KEY)",
            file=sys.stderr,
        )
        return 2
    base_url = args.llm_base_url or resolve_llm_base_url()
    model = args.llm_model or resolve_llm_model()
    if not base_url or not model:
        print(
            "ERROR: endpoint/model not configured (no vendor default exists). "
            "Pass --llm-base-url/--llm-model, save them in the API settings, or "
            "set ANTHROPIC_BASE_URL / ANTHROPIC_MODEL.",
            file=sys.stderr,
        )
        return 2

    backend = AnthropicCompatBackend(
        api_key=api_key,
        base_url=base_url,
        model=model,
        enable_thinking=not args.no_thinking,
        thinking_budget_tokens=args.thinking_budget,
        max_output_tokens=args.max_output_tokens,
    )

    # System prompt (from gemma_postprocess.py for compatibility)
    from rlpe.gemma_postprocess import GEMMA_SYSTEM_PROMPT_ZH

    # Build user prompt + image
    if args.text_only:
        panel_image = None
        panel_path = None
    else:
        panel_path = Path(args.panel) if args.panel else None
        if panel_path is None or not panel_path.exists():
            # auto-discover
            candidates = []
            for sub in ("uploads", "work", "service_work", "output"):
                d = ROOT / sub
                if d.exists():
                    candidates += list(d.glob("**/panels/panel_*.png"))
                    candidates += list(d.glob("**/panels/panel_*.jpg"))
                    candidates += list(d.glob("**/panel_*.png"))
            if not candidates:
                print(
                    "ERROR: no panel images found. Pass --panel or generate some via run_pipeline first.",
                    file=sys.stderr,
                )
                return 3
            panel_path = candidates[0]
        print(f"[1/3] Loading panel: {panel_path}", file=sys.stderr)
        from PIL import Image

        panel_image = Image.open(panel_path).convert("RGB")
        print(f"      size={panel_image.size}", file=sys.stderr)

    user_prompt = (
        "[Caption]\n"
        "Fig. 1. (A, B) Actinomma leptodermum; (C, D) Stylosphaera hispida; "
        "(E) Cenodiscus sp.\n\n"
        "[OCR labels]\n"
        "['A', 'B', 'C', 'D', 'E']\n\n"
        "请判断该panel最可能对应的label与拉丁学名。严格输出JSON。"
    )

    print(
        f"[2/3] Calling LLM LLM (model={args.llm_model}, thinking={'ON' if not args.no_thinking else 'OFF'})...",
        file=sys.stderr,
    )
    t0 = time.time()
    result = backend.infer_panel(
        panel_image=panel_image,
        caption_text="Fig. 1. (A, B) Actinomma leptodermum...",
        ocr_labels=["A", "B", "C", "D", "E"],
        system_prompt=GEMMA_SYSTEM_PROMPT_ZH,
        user_prompt=user_prompt,
    )
    elapsed = time.time() - t0

    print(f"[3/3] Done in {elapsed:.2f}s", file=sys.stderr)
    print("=" * 70)
    print("RESPONSE:")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print("=" * 70)
    print("SUMMARY:")
    print(f"  request_id    = {result.get('request_id')}")
    print(f"  model_version = {result.get('model_version')}")
    print(f"  fallback_used = {result.get('fallback_used')}")
    print(f"  usage         = {result.get('usage', {})}")
    summary = backend.cost_summary()
    print(
        f"  session total = calls={summary['calls']} in={summary['input_tokens']} out={summary['output_tokens']}"
    )
    return 0 if not result.get("fallback_used") else 1


if __name__ == "__main__":
    raise SystemExit(main())
