#!/usr/bin/env python3
"""Cross-model consensus runner (W2 A7, 2026-11-01; claim-aware 2026-11-24).

Runs a SECOND, independent LLM provider over the rows whose band it can
still change and writes the outcome into ``metadata.consensus`` so the
verify layer's ``consensus`` channel can judge it.

The model pair is the USER'S choice (no cost constraint was imposed):
pass two named profiles from ``~/.rlpe/llm_api.json`` via
``--profile-a`` / ``--profile-b`` (defaults: the active profile plus
``--profile-b``). Each profile is a saved {base_url, api_key, model}
preset; the second provider's extraction runs with temperature 0.

Row selection (``--select``):
    eligible  default — rows the second reading can still help: verified,
              no channel contradicted, and the hard channel(s) the policy
              demands confirmed (``rlpe.verify.consensus_eligible``). The
              old default ("only rows already stamped auto_accept")
              cannot work now that consensus is a PREREQUISITE for
              auto-accept: before the second reading no row is
              auto_accept, so the runner would have checked nothing.
    band      legacy — rows with ``metadata.emit_band == --only-band``
    all       every row that carries an image

Two kinds of second reading:
    panel rows        the second model is given the panel image and the
                      caption — NOT the panel's label — and names the
                      species itself, so its answer is independent of the
                      pipeline's figure-number association.
    range-chart rows  no panel image exists: the second model reads the
                      species' row off the CHART image and lists the
                      marked zones -> ``kind: "table_cell"`` sidecar.

Output: a copy of the input matches.jsonl where checked rows carry the
sidecar. Rows that are not checked are passed through untouched. The
verify layer (``rlpe.verify.check_consensus``) reads the sidecar — this
runner does NOT gate anything itself.

Stage-5 self-critique is deliberately NOT usable as a consensus
source (same model family); only a second PROVIDER counts.

Usage:
    python production/llm/run_consensus.py matches_verified.jsonl \
        --profile-b "DeepSeek" [--profile-a "默认"] \
        [--select eligible] [--policy standard] [--out matches_consensus.jsonl]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def _atomic_text_writer(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            yield fh
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rlpe.llm_backends import AnthropicCompatBackend  # noqa: E402
from rlpe.llm_settings import list_providers, load_llm_settings  # noqa: E402
from rlpe.verify import (  # noqa: E402
    CONFIRMED,
    CONTRADICTED,
    check_consensus,
    consensus_eligible,
    is_table_row,
)

CONSENSUS_PROMPT = """You are a micropalaeontology assistant. The image is one
plate/panel from a radiolarian taxonomy paper. List the Latin species names
the printed caption/label assigns to this panel, verbatim including cf./aff./sp.
qualifiers. Answer ONLY a JSON object: {"species": ["..."], "confidence": 0.0-1.0}
If no species is assignable, answer {"species": [], "confidence": 0.0}."""

TABLE_CELL_PROMPT = """You are a micropalaeontology assistant. The image is a range chart
(a species x zone/age matrix) from a radiolarian paper. The user names one species row.
Read that row and list every column (zone / subzone / age) in which it is marked as
present, using the chart's own column labels verbatim; give the numeric age extent only
if the chart has a Ma axis. Answer ONLY a JSON object:
{"species_found": true|false, "zones": ["..."], "range_top_ma": number|null,
 "range_base_ma": number|null, "confidence": 0.0-1.0}
If the species is not in the chart answer {"species_found": false, "zones": [],
"range_top_ma": null, "range_base_ma": null, "confidence": 0.0}."""

# Words that carry no zone identity ("Follicucullus scholasticus Zone" vs
# "F. scholasticus Zone" must match; "cavitata Zone" vs "charveti Zone" must not).
_ZONE_STOPWORDS = frozenset(
    "zone zones subzone subzones assemblage interval concurrent range the of and".split()
)
_ZONE_TOKEN_RE = re.compile(r"[a-z0-9]+")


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


def _load_image(image_path: str | None):
    """BGR image or None (missing file / cv2 unavailable)."""
    if not image_path or not Path(image_path).exists():
        return None
    try:
        import cv2

        return cv2.imread(str(image_path))
    except Exception:  # noqa: BLE001 — degrade to no image
        return None


def extract_species(
    backend: AnthropicCompatBackend, image_path: str | None, caption: str
) -> tuple[list[str], float | None, str | None]:
    """Second-opinion extraction for a PANEL row. Returns (species, confidence, error).

    Round-8 fix (P1-5): the previous call
    ``infer_panel(image_path=..., caption=...)`` matched NO real
    signature — ``infer_panel(panel_image, caption_text, ocr_labels,
    system_prompt, user_prompt)`` — so every image-bearing row raised
    TypeError, was swallowed into ``error`` with ``species=[]``, and
    the consensus channel then CONTRADICTED everything it touched.
    The image is now loaded and passed positionally; a load failure
    degrades to the text-only path.
    """
    try:
        img = _load_image(image_path)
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


def extract_table_cell(
    backend: AnthropicCompatBackend, image_path: str | None, species: str, caption: str
) -> tuple[dict | None, str | None]:
    """Second reading of a RANGE-CHART row: the second model transcribes the
    species' marked zones off the chart image.

    No text-only fallback: without the chart image nothing can be read,
    and a text-only answer would be fabricated.
    """
    img = _load_image(image_path)
    if img is None:
        return None, f"chart image unreadable: {image_path!r}"
    user = f'Species row to read: "{species}"'
    if caption:
        user += f"\nChart caption: {caption}"
    try:
        result = backend.infer_panel(img, caption, [], TABLE_CELL_PROMPT, user)
    except Exception as exc:  # noqa: BLE001 — record, don't kill the batch
        return None, f"{type(exc).__name__}: {exc}"
    return result if isinstance(result, dict) else None, None


def _zone_tokens(label: str) -> list[str]:
    return [t for t in _ZONE_TOKEN_RE.findall(label.lower()) if t not in _ZONE_STOPWORDS]


_ABBREV_MAX_LEN = 3  # "f", "conoc" is NOT an abbreviation under this rule


def zone_labels_match(a: str, b: str) -> bool:
    """Two zone labels name the same zone iff their significant tokens
    (>= 4 chars) are identical, allowing a genus written as an initial.

        "Follicucullus scholasticus Zone" ~ "F. scholasticus Zone"   True
        "Albaillella cavitata Zone"       ~ "A. charveti Zone"      False
        "Albaillella cavitata Zone"       ~ "Albaillella Zone"      False
        "Upper Carnian Subzone"           ~ "Carnian Subzone"       False

    A dropped qualifier ("Upper"), a dropped epithet or another species
    never matches: a positive cell confirmation must be agreement, not
    overlap. The first version compared the "shorter" label's tokens
    against the other's and accepted "Albaillella Zone" for any
    Albaillella zone.
    """
    ta, tb = _zone_tokens(a), _zone_tokens(b)
    sa, sb = {t for t in ta if len(t) >= 4}, {t for t in tb if len(t) >= 4}
    if not sa or not sb:
        return False
    if sa == sb:
        return True
    for subset, superset, other_short in ((sb, sa, tb), (sa, sb, ta)):
        if subset < superset:
            initials = [t for t in other_short if len(t) <= _ABBREV_MAX_LEN]
            # every token the superset has extra must be a genus the
            # other label wrote as one of its initials
            if all(any(tok.startswith(init) for init in initials) for tok in superset - subset):
                return True
    return False


def _num(value) -> float | None:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if f == f else None  # NaN guard


def judge_table_cell(row: dict, result: dict) -> bool | None:
    """Compare the second reading with the cell the first model emitted.

    True  — the second model's zone list contains the row's zone, or
            (no textual match but both sides carry Ma bounds) the two
            age extents overlap.
    False — the second model says the species is not in the chart.
    None  — the species is there but no zone label matched and no Ma
            comparison is possible: the COMPARISON is unreliable here
            (column wording differs), so this is "could not read", not
            a contradiction.
    """
    if result.get("species_found") is False:
        return False
    zones = [str(z).strip() for z in (result.get("zones") or []) if str(z).strip()]
    occ = (row.get("metadata") or {}).get("table_occ") or {}
    row_zone = str(occ.get("biozone") or "").strip()
    if row_zone and any(zone_labels_match(row_zone, z) for z in zones):
        return True
    top, base = _num(result.get("range_top_ma")), _num(result.get("range_base_ma"))
    r_top, r_base = _num(occ.get("range_top_ma")), _num(occ.get("range_base_ma"))
    if None not in (top, base, r_top, r_base):
        lo1, hi1 = sorted((r_top, r_base))
        lo2, hi2 = sorted((top, base))
        return min(hi1, hi2) - max(lo1, lo2) > 0.0
    return None


def _selected(row: dict, select: str, only_band: str, policy: str) -> bool:
    if select == "all":
        return True
    if select == "band":
        return ((row.get("metadata") or {}).get("emit_band")) == only_band
    return consensus_eligible(row, policy=policy)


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
        "--select",
        choices=("eligible", "band", "all"),
        default="eligible",
        help="which rows to re-read (default eligible — see module docstring)",
    )
    parser.add_argument(
        "--policy",
        choices=("annotate", "standard", "strict"),
        default="standard",
        help="policy the eligibility test assumes (annotate behaves as standard)",
    )
    parser.add_argument(
        "--only-band",
        default="auto_accept",
        help="legacy selector, only with --select band",
    )
    parser.add_argument(
        "--include-all-rows",
        action="store_true",
        help="equivalent to --select all (kept for compatibility)",
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    select = "all" if args.include_all_rows else args.select

    backend_b = _backend_from_profile(args.profile_b)
    _ = _backend_from_profile(args.profile_a)  # validates profile-a exists

    out_path = args.out or args.src.with_name(args.src.stem + "_consensus" + args.src.suffix)
    if args.src.resolve() == out_path.resolve():
        print("--out must not be the same file as the input", file=sys.stderr)
        return 2
    n_rows = n_eligible = n_checked = n_panel = n_table = 0
    states = {CONFIRMED: 0, CONTRADICTED: 0}
    with args.src.open(encoding="utf-8") as fin, _atomic_text_writer(out_path) as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            n_rows += 1
            md = row.get("metadata") or {}
            caption = str(md.get("caption") or row.get("caption") or "")
            models = [
                # Round-8 fix (P2-2): profile-a is validated but its
                # opinion is whatever produced the batch row — read
                # the row's own model stamp instead of claiming a
                # named profile participated in THIS comparison.
                str(md.get("llm_model_version") or "unverified-batch-model"),
                args.profile_b,
            ]
            cons: dict | None = None
            if _selected(row, select, args.only_band, args.policy):
                n_eligible += 1
                species = str(row.get("species") or "").strip()
                if is_table_row(md):
                    result, error = extract_table_cell(
                        backend_b, row.get("chart_path"), species, caption
                    )
                    cons = {"kind": "table_cell", "models": models, "second_model": args.profile_b}
                    if error or result is None:
                        cons["error"] = error or "second model returned no JSON object"
                        cons["present"] = None
                    else:
                        cons["present"] = judge_table_cell(row, result)
                        cons["species_found"] = result.get("species_found")
                        cons["zones"] = [str(z) for z in (result.get("zones") or [])][:12]
                        for key in ("range_top_ma", "range_base_ma"):
                            if _num(result.get(key)) is not None:
                                cons[key] = _num(result.get(key))
                    n_table += 1
                elif row.get("panel_path"):
                    species_list, conf, error = extract_species(
                        backend_b, row.get("panel_path"), caption
                    )
                    cons = {
                        "models": models,
                        "second_model": args.profile_b,
                        "species": species_list,
                    }
                    if conf is not None:
                        cons["confidence"] = conf
                    if error:
                        cons["error"] = error
                    n_panel += 1
            if cons is not None:
                md["consensus"] = cons
                row["metadata"] = md
                n_checked += 1
                state = check_consensus(row).state
                if state in states:
                    states[state] += 1
                if n_checked % 200 == 0:
                    # a real batch spends hours here; the release chain streams
                    # this into its step log so the run can be followed live
                    print(
                        f"consensus: {n_checked} rows re-read "
                        f"(agree {states[CONFIRMED]}, disagree {states[CONTRADICTED]})",
                        file=sys.stderr,
                        flush=True,
                    )
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(
        f"rows {n_rows}, eligible {n_eligible}, consensus-checked {n_checked} "
        f"(panel {n_panel}, range-chart {n_table}) | agree {states[CONFIRMED]} "
        f"disagree {states[CONTRADICTED]}"
    )
    print(f"written: {out_path}")
    if n_eligible and not n_checked:
        # every eligible row lacked an image: nothing was actually
        # verified, which must not look like a clean run
        print(
            "WARNING: no eligible row carried a panel/chart image — no second reading happened",
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
