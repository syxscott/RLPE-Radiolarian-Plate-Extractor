#!/usr/bin/env python3
"""Cross-model consensus runner (W2 A7, 2026-11-01).

For every row already selected as a CANDIDATE for auto-accept, re-extract
the panel→species mapping with a SECOND, independent LLM provider and
write the outcome into ``metadata.consensus`` so the verify layer's
``consensus`` channel can judge it.

The model pair is the USER'S choice (no cost constraint was imposed):
pass two named profiles from ``~/.rlpe/llm_api.json`` via
``--profile-a`` / ``--profile-b`` (defaults: the active profile plus
``--profile-b``). Each profile is a saved {base_url, api_key, model}
preset; the second provider's extraction runs with temperature 0.

Output: a copy of the input matches.jsonl where candidate rows carry
``metadata["consensus"] = {"models": [...], "species": [...],
"agreement": bool|None}``. Rows that are NOT candidates are passed
through untouched. The verify layer (``rlpe.verify.check_consensus``)
reads this sidecar — this runner does NOT gate anything itself.

Stage-5 self-critique is deliberately NOT usable as a consensus
source (same model family); only a second PROVIDER counts.

Usage:
    python production/run_consensus.py matches.jsonl \
        --profile-b "DeepSeek" [--profile-a "默认"] \
        [--only-band auto_accept] [--out matches_consensus.jsonl]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rlpe.llm_backends import AnthropicCompatBackend  # noqa: E402
from rlpe.llm_settings import list_providers, load_llm_settings  # noqa: E402

CONSENSUS_PROMPT = """You are a micropalaeontology assistant. The image is one
plate/panel from a radiolarian taxonomy paper. List the Latin species names
the printed caption/label assigns to this panel, verbatim including cf./aff./sp.
qualifiers. Answer ONLY a JSON object: {"species": ["..."], "confidence": 0.0-1.0}
If no species is assignable, answer {"species": [], "confidence": 0.0}."""


def _backend_from_profile(profile_name: str | None) -> AnthropicCompatBackend:
    providers = {p.name: p for p in list_providers()}
    if profile_name:
        if profile_name not in providers:
            raise SystemExit(
                f"profile {profile_name!r} not in ~/.rlpe/llm_api.json "
                f"(available: {sorted(providers)})"
            )
        p = providers[profile_name]
        kwargs = {"api_key": p.api_key, "base_url": p.base_url, "model": p.model}
    else:
        s = load_llm_settings()
        if s.is_empty:
            raise SystemExit("no active LLM profile and no --profile-a given")
        kwargs = {"api_key": s.api_key, "base_url": s.base_url, "model": s.model}
    if not kwargs.get("api_key") or not kwargs.get("model"):
        raise SystemExit(f"profile {profile_name!r} incomplete (key/model missing)")
    return AnthropicCompatBackend(**kwargs)


def extract_species(
    backend: AnthropicCompatBackend, image_path: str | None, caption: str
) -> tuple[list[str], float | None, str | None]:
    """Second-opinion extraction. Returns (species, confidence, error).

    Round-8 fix (P1-5): the previous call
    ``infer_panel(image_path=..., caption=...)`` matched NO real
    signature — ``infer_panel(panel_image, caption_text, ocr_labels,
    system_prompt, user_prompt)`` — so every image-bearing row raised
    TypeError, was swallowed into ``error`` with ``species=[]``, and
    the consensus channel then CONTRADICTED everything it touched.
    The image is now loaded and passed positionally; a load failure
    degrades to the text-only path (which was the only one that ever
    worked).
    """
    try:
        img = None
        if image_path and Path(image_path).exists():
            try:
                import cv2

                img = cv2.imread(str(image_path))
            except Exception:  # noqa: BLE001 — degrade to text-only
                img = None
        if img is not None:
            result = backend.infer_panel(img, caption, [], CONSENSUS_PROMPT, caption or "{}")
        else:
            result = backend.infer_text(system_prompt=CONSENSUS_PROMPT, user_prompt=caption or "{}")
    except Exception as exc:  # noqa: BLE001 — record, don't kill the batch
        return [], None, f"{type(exc).__name__}: {exc}"
    species_raw = result.get("species")
    if isinstance(species_raw, str):
        species = [species_raw]
    elif isinstance(species_raw, list):
        species = [str(s).strip() for s in species_raw if str(s).strip()]
    else:
        species = []
    try:
        conf = float(result.get("confidence"))
    except (TypeError, ValueError):
        conf = None
    return species, conf, None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path)
    parser.add_argument(
        "--profile-a", default=None, help="primary profile name (default: active settings)"
    )
    parser.add_argument(
        "--profile-b", required=True, help="SECOND provider profile name (the consensus voice)"
    )
    parser.add_argument(
        "--only-band",
        default="auto_accept",
        help="only consensus-check rows with this emit_band stamp "
        "(default auto_accept — consensus runs on candidates)",
    )
    parser.add_argument(
        "--include-all-rows",
        action="store_true",
        help="consensus-check every row, not just candidates",
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    backend_b = _backend_from_profile(args.profile_b)
    _ = _backend_from_profile(args.profile_a)  # validates profile-a exists

    out_path = args.out or args.src.with_name(args.src.stem + "_consensus" + args.src.suffix)
    n_rows = n_checked = n_agree = 0
    with args.src.open(encoding="utf-8") as fin, out_path.open("w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            n_rows += 1
            md = row.get("metadata") or {}
            band = md.get("emit_band")
            target = args.include_all_rows or band == args.only_band
            if target and row.get("panel_path"):
                species, conf, error = extract_species(
                    backend_b,
                    row.get("panel_path"),
                    str(md.get("caption") or row.get("caption") or ""),
                )
                cons = {
                    # Round-8 fix (P2-2): profile-a is validated but its
                    # opinion is whatever produced the batch row — read
                    # the row's own model stamp instead of claiming a
                    # named profile participated in THIS comparison.
                    "models": [
                        str(md.get("llm_model_version") or "unverified-batch-model"),
                        args.profile_b,
                    ],
                    "second_model": args.profile_b,
                    "species": species,
                }
                if conf is not None:
                    cons["confidence"] = conf
                if error:
                    cons["error"] = error
                md["consensus"] = cons
                row["metadata"] = md
                n_checked += 1
                if error is None and (row.get("species") or "").strip().lower() in [
                    s.lower() for s in species
                ]:
                    n_agree += 1
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"rows {n_rows}, consensus-checked {n_checked}, agree {n_agree}")
    print(f"written: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
