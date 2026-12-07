"""Regression tests for the 2026-12-07 bot-review (semgrep) hardening.

``bot-review`` runs semgrep with ``--error`` over ``p/python``,
``p/security-audit`` and ``p/secrets``. This round the gate turned red
with five findings:

1. ``src/rlpe/_llm_caption.py`` — a debug log whose text contained the
   word "tokenizer" was reported as
   ``python-logger-credential-disclosure`` (the rule pattern-matches
   secret-ish words in log messages).
2. ``src/rlpe/exporters/archive.py`` — ``xml.sax.saxutils.quoteattr``
   triggered ``use-defused-xml`` (stdlib ``xml`` import).
3./4. ``src/rlpe/grobid.py`` — ``import xml`` and
   ``import xml.etree.ElementTree as ET`` triggered
   ``use-defused-xml``.
5. ``src/rlpe/tei.py`` — ``import xml.etree.ElementTree as ET`` triggered
   ``use-defused-xml``.

None of them parsed XML with the stdlib parser — the actual parsing
already goes through ``defusedxml`` — but the rule is about the import,
so the imports are gone (see ``rlpe.xml_utils``). These tests pin that
behaviour down so it cannot silently come back.
"""

from __future__ import annotations

import ast
import re
import xml.etree.ElementTree as ET
from pathlib import Path

from rlpe.exporters.archive import DwCAOptions, _build_meta_xml
from rlpe.xml_utils import quote_xml_attr

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src" / "rlpe"

# Words the semgrep ``python-logger-credential-disclosure`` rule treats as
# credential material inside a log message.
CREDENTIAL_WORDS = re.compile(r"token|password|passwd|secret|api[-_ ]?key|credential", re.I)


def _stdlib_xml_imports(path: Path) -> list[str]:
    """Return every stdlib ``xml`` import found in *path*.

    Uses the AST (not a regex) so text inside docstrings or comments is
    not mistaken for an import.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] == "xml":
                    found.append(f"{path.name}:{node.lineno} import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if module.split(".")[0] == "xml":
                found.append(f"{path.name}:{node.lineno} from {module} import ...")
    return found


def test_no_stdlib_xml_import_in_package() -> None:
    """No module under ``src/rlpe`` may import the stdlib ``xml`` package.

    The CI semgrep gate (``use-defused-xml``) rejects every stdlib
    ``xml`` import, even when the module never parses XML with it.
    """
    offenders: list[str] = []
    for path in sorted(SRC_ROOT.rglob("*.py")):
        offenders.extend(_stdlib_xml_imports(path))
    assert not offenders, (
        "stdlib xml imports re-introduced (semgrep use-defused-xml would fail):\n"
        + "\n".join(offenders)
    )


def test_quote_xml_attr_matches_stdlib_quoteattr() -> None:
    """``quote_xml_attr`` must be byte-identical to the stdlib helper.

    The helper replaced ``xml.sax.saxutils.quoteattr`` inside
    ``_build_meta_xml``; if the two ever diverge, ``meta.xml`` would
    stop matching what strict GBIF validators expect.
    """
    from xml.sax.saxutils import quoteattr

    cases = [
        "",
        "plain",
        "\t",
        "\n",
        "\r",
        "\r\n",
        '"',
        "'",
        "'\"",
        "a&b<c>d",
        "wei\u00f1",
        "tab\there",
        'quote"inside',
        "amp&amp;",
    ]
    for value in cases:
        assert quote_xml_attr(value) == quoteattr(value), (
            f"quote_xml_attr disagrees with stdlib quoteattr for {value!r}"
        )


def test_meta_xml_delimiters_still_escaped() -> None:
    """``meta.xml`` must still declare real tab / newline delimiters.

    Guards the replacement of ``quoteattr`` with ``quote_xml_attr``: a
    tab must serialise as ``&#9;`` and a newline as ``&#10;`` so that
    a parser reads back the original characters.
    """
    meta_xml = _build_meta_xml(DwCAOptions())
    assert 'fieldsTerminatedBy="&#9;"' in meta_xml
    assert 'linesTerminatedBy="&#10;"' in meta_xml

    root = ET.fromstring(meta_xml)
    core = root.find("{http://rs.tdwg.org/dwc/text/}core")
    assert core is not None
    assert core.attrib["fieldsTerminatedBy"] == "\t"
    assert core.attrib["linesTerminatedBy"] == "\n"
    assert core.attrib["fieldsEnclosedBy"] == DwCAOptions().fields_enclosed_by

    # A quote inside an attribute value is the case where the stdlib
    # helper switches to single quotes — it must survive the round-trip.
    quoted = _build_meta_xml(DwCAOptions(fields_enclosed_by='"'))
    quoted_core = ET.fromstring(quoted).find("{http://rs.tdwg.org/dwc/text/}core")
    assert quoted_core is not None
    assert quoted_core.attrib["fieldsEnclosedBy"] == '"'


def test_llm_caption_debug_log_has_no_credential_wording() -> None:
    """The caption-truncation debug log must not read as a credential.

    ``semgrep``'s ``python-logger-credential-disclosure`` rule flags log
    messages containing secret-ish words ("token" among them) — the
    message said "tokenizer failed" and the gate turned red.
    """
    source = (SRC_ROOT / "_llm_caption.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    messages: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not isinstance(func, ast.Attribute) or func.attr not in {
            "debug",
            "info",
            "warning",
            "error",
            "exception",
        }:
            continue
        if not isinstance(func.value, ast.Name) or func.value.id != "logger":
            continue
        for arg in node.args:
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                messages.append(arg.value)
    assert messages, "expected at least one logger call in _llm_caption.py"
    for message in messages:
        assert not CREDENTIAL_WORDS.search(message), (
            f"log message would trip semgrep python-logger-credential-disclosure: {message!r}"
        )
