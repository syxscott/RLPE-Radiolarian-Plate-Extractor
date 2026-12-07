"""XML helpers that do not import the standard library ``xml`` package.

Audit 2026-12-07 (bot-review / semgrep): the CI semgrep gate runs
`p/security-audit`, whose `use-defused-xml` rule rejects any import of
the stdlib ``xml`` package. Two of our modules still imported it:

* ``src/rlpe/tei.py`` and ``src/rlpe/grobid.py`` imported
  ``xml.etree.ElementTree`` **only** for the ``Element`` type and the
  ``ParseError`` class — all actual parsing already goes through
  ``defusedxml``.
* ``src/rlpe/exporters/archive.py`` imported
  ``xml.sax.saxutils.quoteattr`` **only** to escape XML attribute
  values — it never parses XML.

Both are legitimate, non-XXE uses, but the stdlib import is exactly the
pattern the rule guards against, so this module removes the import
entirely instead of suppressing the rule:

* :class:`XmlElement` — a structural type for the elements returned by
  ``defusedxml``. ``defusedxml.ElementTree`` re-exports
  ``ParseError`` but deliberately does **not** re-export the
  ``Element`` class, and importing the stdlib module just for the
  annotation would reopen the door the rule guards.
* :func:`quote_xml_attr` — a byte-for-byte re-implementation of
  ``xml.sax.saxutils.quoteattr`` (stdlib behaviour, including its
  single-quote fallback for values that contain a double quote).
  ``tests/test_audit_all_2026_12_05_xml_hardening.py` diffs the two
  implementations against each other so the behaviour cannot drift.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Protocol


class XmlElement(Protocol):
    """Structural type of the XML elements ``defusedxml`` hands back.

    The stdlib ``xml.etree.ElementTree.Element`` class is not imported
    anywhere in ``src/rlpe`` (see the module docstring), so the
    attributes and methods actually used by the TEI/GROBID parsers are
    declared here instead.
    """

    tag: str
    attrib: dict[str, str]

    def find(self, path: str, namespaces: dict[str, str] | None = ...) -> XmlElement | None: ...

    def findall(self, path: str, namespaces: dict[str, str] | None = ...) -> list[XmlElement]: ...

    def itertext(self) -> Iterator[str]: ...


def quote_xml_attr(value: str) -> str:
    """Quote *value* for use as an XML attribute value.

    Mirrors ``xml.sax.saxutils.quoteattr`` exactly:

    * ``&``, ``<`` and ``>`` become ``&amp;``, ``&lt;``, ``&gt;``
    * tab / newline / carriage return become the numeric references
      ``&#9;``, ``&#10;``, ``&#13;`` (a literal tab or newline
      inside an attribute is normalised to a space by XML parsers, so
      they MUST be escaped)
    * a value containing a double quote is wrapped in single quotes
      unless it also contains a single quote, in which case the double
      quote is escaped as ``&quot;``
    """
    data = value.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    data = data.replace("\n", "&#10;").replace("\r", "&#13;").replace("\t", "&#9;")
    if '"' in data:
        if "'" in data:
            return '"' + data.replace('"', "&quot;") + '"'
        return "'" + data + "'"
    return '"' + data + '"'
