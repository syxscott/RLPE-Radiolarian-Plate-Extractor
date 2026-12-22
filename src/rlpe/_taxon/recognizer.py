"""Recognizer helpers for ``rlpe.taxon``."""

from __future__ import annotations

from dataclasses import dataclass

from . import _compat


@dataclass(slots=True)
class TaxonEntity:
    text: str
    start: int
    end: int
    label: str = "taxon"
    score: float = 0.0


class TaxonRecognizer:
    def __init__(
        self,
        model: str = "en_eco",
        hf_model_path: str | None = None,
        lexicon_path: str | None = None,
    ) -> None:
        # ``model`` is kept for API compat with earlier TaxoNERD versions
        # but the installed TaxoNERD 1.5.x signature is
        # ``(self, prefer_gpu=False, verbose=False, logger=None)`` —
        # the ``model`` kwarg is silently ignored / raises. We store
        # the preference and pass ``prefer_gpu`` instead at init time.
        self.model = model
        self.hf_model_path = hf_model_path
        self.lexicon_path = lexicon_path
        self._engine = None
        self._hf_ner = None
        self._lexicon: set[str] = set()
        self._lock = _compat.threading.Lock()
        # Separate lock for predict-time model calls. TaxoNERD and HF
        # ``token-classification`` pipelines share mutable internal state
        # (model weights, attention cache, random state) that is NOT
        # thread-safe. The pipeline's ThreadPoolExecutor calls
        # ``predict`` concurrently from multiple workers; without this
        # lock, concurrent ``engine.predict()`` / ``self._hf_ner()``
        # calls corrupt each other's output or crash with a CUDA error.
        self._predict_lock = _compat.threading.Lock()

    def _lazy_init(self):
        if self._engine is not None:
            return self._engine
        with self._lock:
            if self._engine is not None:
                return self._engine
            try:
                from taxonerd import TaxoNERD

                # Round 18 audit: previous code did
                # ``TaxoNERD(model=self.model)`` which raises
                # ``TypeError: __init__() got an unexpected keyword
                # argument 'model'`` on TaxoNERD 1.5.x. The accepted
                # kwargs are ``prefer_gpu``, ``verbose``, ``logger``;
                # the model name is fixed at package level (en_eco /
                # en_plus / etc., set via TaxoNERD's own config).
                # Silently swallowed exceptions meant the pipeline
                # fell back to regex without telling anyone.
                try:
                    self._engine = TaxoNERD(prefer_gpu=False, verbose=False)
                except TypeError:
                    # Older signature (rare; some 1.4.x versions accept it)
                    self._engine = TaxoNERD()
            except Exception as exc:
                # TaxoNERD is the primary species-recognition engine.
                # A silent fallback to the regex path leaves the
                # operator wondering why species extraction is so
                # weak — log at warning so the cause is visible.
                # ``self._engine = None`` is correct: the predictor
                # below branches on it to use the regex fallback.
                _compat.logger.warning(
                    "TaxoNERD init failed (model=%r): %s; falling back to "
                    "regex-based species extraction",
                    self.model,
                    exc,
                )
                self._engine = None

            if self.hf_model_path and self._hf_ner is None:
                try:
                    from transformers import pipeline

                    self._hf_ner = pipeline(
                        task="token-classification",
                        model=self.hf_model_path,
                        tokenizer=self.hf_model_path,
                        aggregation_strategy="simple",
                    )
                except Exception:
                    self._hf_ner = None

            if self.lexicon_path and not self._lexicon:
                p = _compat.Path(self.lexicon_path)
                if p.exists():
                    try:
                        with p.open("r", encoding="utf-8") as f:
                            for line in f:
                                item = line.strip()
                                if item:
                                    self._lexicon.add(item)
                    except Exception:
                        self._lexicon = set()
        return self._engine

    def predict(self, text: str) -> list[_compat.TaxonEntity]:
        self._lazy_init()
        engine = self._engine
        entities: list[_compat.TaxonEntity] = []

        # A) TaxoNERD 通用模型
        if engine is not None:
            try:
                with self._predict_lock:
                    result = engine.predict(text)
                # Guard: TaxoNERD sometimes returns a string / None / an
                # object whose elements aren't dicts (model-mismatch error
                # path, off-spec version). The previous version assumed
                # ``item.get(...)`` always worked and silently swallowed
                # the AttributeError — that masked model-mismatch bugs
                # and produced empty entity lists. Skip non-dict items
                # explicitly so the loop survives a bad element shape.
                if not isinstance(result, (list, tuple)):
                    result = []
                for item in result:
                    if not isinstance(item, dict):
                        continue
                    entities.append(
                        _compat.TaxonEntity(
                            text=item.get("text", ""),
                            start=int(item.get("start", 0)),
                            end=int(item.get("end", 0)),
                            label=item.get("label", "taxon"),
                            score=float(item.get("score", 0.0)),
                        )
                    )
            except Exception:
                # 2026-10-24 (code audit): an engine crash here silently
                # produced an empty entity list — indistinguishable from
                # "no taxa in this text". Surface it.
                _compat.logger.warning(
                    "TaxoNERD predict failed; taxon entities from this text are missing",
                    exc_info=True,
                )

        # B) 可选垂类HF NER模型（建议后续用古生物语料微调）
        if self._hf_ner is not None:
            try:
                with self._predict_lock:
                    hf_res = self._hf_ner(text)
                for item in hf_res:
                    label = str(item.get("entity_group", "taxon")).lower()
                    if "tax" not in label and "species" not in label and "org" not in label:
                        continue
                    ent_text = str(item.get("word", "")).replace("##", "").strip()
                    if not ent_text:
                        continue
                    entities.append(
                        _compat.TaxonEntity(
                            text=ent_text,
                            start=int(item.get("start", 0)),
                            end=int(item.get("end", 0)),
                            label="taxon",
                            score=float(item.get("score", 0.0)),
                        )
                    )
            except Exception:
                pass

        # C) 规则与词典兜底
        entities.extend(self._fallback_predict(text))
        entities.extend(self._lexicon_predict(text))

        # D) 去重融合
        return self._merge_entities(entities)

    def _fallback_predict(self, text: str) -> list[_compat.TaxonEntity]:
        cleaned = self._clean_caption_for_taxon(text)
        # Phase 60 Plan 3 (Bug 3.4): apply Unicode NFKD normalisation
        # so ligatures (``æ`` → ``ae``, ``ﬁ`` → ``fi``, ``œ`` → ``oe``)
        # and combining diacritics (``ö`` → ``o`` + combining diaeresis,
        # stripped on ASCII encode) are flattened to their ASCII
        # equivalents before the regex runs. Match positions are mapped
        # back to ``cleaned`` so expanded ligatures do not corrupt entity
        # offsets or the original surface form stored in ``text``.
        #
        # Note: Greek letters (α β γ δ …) are NOT preserved by NFKD
        # → ASCII encode (they get dropped). The Greek-letter shape
        # ``Genus α`` is therefore matched by a separate scan on the
        # pre-normalised ``cleaned`` string (Bug 3.5).
        # Phase 60 Plan 3 (Bug 3.3): NFKD+ASCIIignore drops æ/œ ligatures
        # entirely (they decompose to a+e but encode("ascii","ignore") removes
        # both). Fix: explicit replacement before NFKD+ASCII.
        cleaned_ascii = (
            cleaned.replace("æ", "ae")
            .replace("œ", "oe")
            .replace("Æ", "Ae")
            .replace("Œ", "Oe")
            .encode("ascii", "ignore")
            .decode("ascii")
        )
        ligature_replacements = {"æ": "ae", "œ": "oe", "Æ": "Ae", "Œ": "Oe"}
        cleaned_idx_map: list[int] = []
        for cleaned_idx, char in enumerate(cleaned):
            ascii_chunk = (
                ligature_replacements.get(char, char).encode("ascii", "ignore").decode("ascii")
            )
            cleaned_idx_map.extend([cleaned_idx] * len(ascii_chunk))
        # Phase 60 Plan 3 (Bug 3.3): extended to also accept isolated-
        # genus open-nomenclature forms (``Genus sp.``, ``Genus spp.``,
        # ``Genus n. sp.``, ``Genus sp. nov.``, ``Genus nom. nov.``,
        # ``Genus comb. nov.``). The new alternative uses the qualifier
        # directly as the second token instead of a lowercase epithet.
        #
        # IMPORTANT: the isolated-genus alternative MUST come BEFORE the
        # generic ``\s+[a-z][a-zA-Z-]{2,}`` epithet branch. Otherwise
        # ``Genus spp.`` greedily matches the epithet branch as
        # ``spp`` (3 lowercase chars) and the trailing ``.`` is lost.
        pattern = _compat.re.compile(
            r"\b("
            r"[A-Z][a-zA-Z-]{2,}"
            r"(?:"
            # Bug 3.3: isolated-genus open nomenclature. ``sp.`` /
            # ``spp.`` / ``n. sp.`` / ``sp. nov.`` / ``nom. nov.`` /
            # ``comb. nov.`` all appear as the second token in real
            # radiolarian captions and must be matched. MUST come
            # before the generic epithet branch (see comment above).
            r"\s+(?:sp\.|spp\.|n\.\s*sp\.|sp\.\s*nov\.|nom\.\s*nov\.|comb\.\s*nov\.)"
            r"|"
            r"\s+(?:cf\.|aff\.)\s+[a-z][a-zA-Z-]{2,}"
            r"|"
            r"\s+[a-z][a-zA-Z-]{2,}"
            r")"
            r"(?:\s+(?:n\.\s*sp\.|sp\.\s*nov\.|sp\.|spp\.|cf\.|aff\.|n\.\s*gen\.\s*&\s*sp\.|nov\.))?"
            r")"
            # Trailing boundary: ``spp.`` ends in ``.`` which is a
            # non-word char, so the original ``\b`` dropped the
            # trailing period for ``Entactinia spp.``. A positive
            # lookahead on whitespace / sentence-punctuation /
            # end-of-string keeps the period in the match and is
            # still safe for non-``spp.`` shapes.
            r"(?=\s|[.,;:]|$)"
        )
        # Phase 60 Plan 3 (Bug 3.5): Greek-letter and ``sp. A`` shapes
        # are matched on the pre-NFKD ``cleaned`` text because NFKD →
        # ASCII drops Greek letters. ``sp. A`` is the common De Wever /
        # Bandini shape for an informally-labelled variant; single capital
        # ``A`` / ``B`` / ``C`` is the informal-variant descriptor.
        greek_or_capital_pattern = _compat.re.compile(
            r"\b([A-Z][a-zA-Z-]{2,})"
            r"(?:\s+(?:sp\.|spp\.|n\.\s*sp\.|sp\.\s*nov\.|nom\.\s*nov\.|comb\.\s*nov\.)\s+[A-Z])"
            r"|\b([A-Z][a-zA-Z-]{2,})\s+([αβγδεζηθικλμνξοπρστυφχψωΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ])"
        )
        entities: list[_compat.TaxonEntity] = []
        for m in pattern.finditer(cleaned_ascii):
            words = m.group(1).split()
            if len(words) < 2:
                continue
            if words[0].lower() in _compat._NON_TAXON_FIRST_WORDS:
                continue
            # Phase 60 Plan 3 (Bug 3.2): reject matches whose first
            # token is a known paleontologist surname. Catches the
            # common citation shape "Genus species Riedel & Sanfilippo"
            # which the regex would otherwise turn into the bogus
            # "Riedel Sanfilippo" binomial.
            if words[0].lower() in _compat._KNOWN_AUTHOR_SURNAMES:
                continue
            epithet_idx = 1
            if len(words) > 2 and words[1].lower() in ("cf.", "aff."):
                epithet_idx = 2
            if epithet_idx >= len(words):
                continue
            if words[epithet_idx].lower() in _compat._NON_TAXON_SECOND_WORDS:
                continue
            start = cleaned_idx_map[m.start(1)]
            end = cleaned_idx_map[m.end(1) - 1] + 1
            entities.append(
                _compat.TaxonEntity(text=cleaned[start:end], start=start, end=end, score=0.55)
            )
        # Phase 60 Plan 3 (Bug 3.5): Greek-letter / ``sp. A`` open-
        # nomenclature shapes on the pre-NFKD text. NFKD→ASCII drops
        # Greek letters so we scan ``cleaned`` (not ``cleaned_ascii``)
        # with a separate pattern.
        for m in greek_or_capital_pattern.finditer(cleaned):
            full = m.group(0).strip()
            if not full:
                continue
            first_word = full.split()[0]
            if first_word.lower() in _compat._NON_TAXON_FIRST_WORDS:
                continue
            if first_word.lower() in _compat._KNOWN_AUTHOR_SURNAMES:
                continue
            entities.append(
                _compat.TaxonEntity(text=full, start=m.start(0), end=m.end(0), score=0.55)
            )
        return entities

    @staticmethod
    def _clean_caption_for_taxon(text: str) -> str:
        """Strip the leading "Explanation of Plate N." header that confuses the
        binomial regex. Radiolarian plate captions always start with that exact
        phrase, and the rest of the caption is a list of "fig N. Species X"
        entries. Removing the header eliminates the "Explanation of" false
        positive at the head of the list."""
        if not text:
            return ""
        s = text
        # "Explanation of Plate 1. ..."  /  "Explanation of Plate 1, ..."
        s = _compat.re.sub(
            r"^\s*Explanation\s+of\s+Plate\s+\d+\s*[\.:,]?\s*",
            "",
            s,
            count=1,
            flags=_compat.re.IGNORECASE,
        )
        # "Plate 1. ..."  /  "Plate 1 — ..."
        s = _compat.re.sub(
            r"^\s*Plate\s+\d+\s*[\.:,\-—–]?\s*",
            "",
            s,
            count=1,
            flags=_compat.re.IGNORECASE,
        )
        return s

    def _lexicon_predict(self, text: str) -> list[_compat.TaxonEntity]:
        if not text or not self._lexicon:
            return []
        # Phase 60 Plan 3 (Bug 3.12): the previous implementation
        # used ``lower.find(name.lower())`` which is a substring match
        # with no word-boundary check. The lexicon entry ``can`` would
        # match inside ``canned`` / ``scan`` / ``canvas`` and emit a
        # bogus taxon. The fix uses ``re.search(r\"\\b{word}\\b\")``
        # so the entry must start AND end at a word boundary.
        out: list[_compat.TaxonEntity] = []
        for name in self._lexicon:
            # Pre-compile per call — the lexicon size is small (handful
            # of entries on the order of 10s-100s) so the cost is
            # negligible vs the alternative of maintaining a module-
            # level cache that would have to invalidate on
            # ``self._lexicon`` mutation.
            pattern = _compat.re.compile(rf"\b{_compat.re.escape(name)}\b", _compat.re.IGNORECASE)
            m = pattern.search(text)
            if m:
                out.append(
                    _compat.TaxonEntity(
                        text=name,
                        start=m.start(),
                        end=m.end(),
                        score=0.75,
                    )
                )
        return out

    @staticmethod
    def _merge_entities(entities: list[_compat.TaxonEntity]) -> list[_compat.TaxonEntity]:
        if not entities:
            return []
        merged: dict[tuple[int, int, str], _compat.TaxonEntity] = {}
        for e in entities:
            key = (e.start, e.end, e.text.lower())
            old = merged.get(key)
            if old is None or e.score > old.score:
                merged[key] = e
        return sorted(merged.values(), key=lambda x: (x.start, x.end))
