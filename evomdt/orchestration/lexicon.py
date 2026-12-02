"""Concept lexicon: maps free text to drug, regimen and procedure concepts, and dossier text to conditions.

Matching is deterministic and conservative. Concepts named after an exclusion cue ("without bleomycin",
"instead of TACE") are returned separately, so an action is not treated as giving what it rules out.
Condition detection applies NegEx-style negation within the sentence ("no history of heart failure").
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

NEGATION_BEFORE = re.compile(
    r"\b(no|not|denies|denied|denying|without|negative for|no history of|no evidence of|absence of|absent|free of|"
    r"ruled out|rule out|never|non|nor|unremarkable for|resolved)\b[^.;:]*$",
    re.I,
)
NEGATION_AFTER = re.compile(r"^[^.;:]{0,25}\b(ruled out|excluded|negative|absent|not (present|detected|seen)|was not|resolved)\b", re.I)
SCOPE_BREAK = re.compile(r"\b(but|however|although|though|except|apart from|aside from)\b", re.I)
# Cues meaning the concept is NOT given. "Stop X if ..." or "hold X for ..." are deliberately absent: X is given
# until then, so it must stay blockable.
EXCLUSION_CUE = re.compile(
    r"\b(without|omit|omitting|omitted|instead of|excluding|exclude|except|minus|rather than|in place of|avoid|avoiding|"
    r"no|not|replace|replacing|switch from|switching from|de-escalate from|"
    r"precludes?|precluding|contraindicat\w*|ineligible for|unsuitable for|intoleran\w* (?:of|to)|unable to (?:receive|tolerate))"
    r"\b[\w\s,/-]{0,30}$",
    re.I,
)
# Cues meaning the concept is named only as timing context, not administered by this action:
# "Initiate DAA therapy (timing relative to surgery)", "start entecavir before rituximab", "post-resection CT".
# Found in the first live run (2026-11-08): a DAA action was removed because Safety had blocked surgery.
CONTEXT_CUE = re.compile(
    r"\b(relative to|before|after|prior to|following|until|pending|ahead of|in preparation for|bridg(?:e|ing) to|"
    r"during|while on|throughout|in the setting of|at the time of|timing of)\b[\w\s,/()-]{0,25}$",
    re.I,
)
CONTEXT_PREFIX = re.compile(r"\b(post|pre|peri)-$", re.I)
HYPERSENSITIVITY = re.compile(r"\b(allerg\w*|hypersensitiv\w*|anaphyla\w*|intoleran\w*)\b", re.I)
SENTENCE = re.compile(r"[^.;\n]+")

SYSTEMIC_CLASSES = frozenset({"chemotherapy", "immunotherapy", "her2_targeted_therapy", "egfr_tki"})
NON_ONCOLOGY_DRUGS = frozenset({"warfarin"})


@dataclass
class ConceptMatch:
    concepts: list[str] = field(default_factory=list)  # Administered or performed by this action.
    excluded: list[str] = field(default_factory=list)  # Explicitly not given ("avoid X", "without X").
    context: list[str] = field(default_factory=list)  # Named only as timing context ("before surgery").


def _word_pattern(term: str, case_sensitive: bool) -> re.Pattern[str]:
    escaped = re.escape(term).replace(r"\ ", r"[\s-]+")
    return re.compile(rf"(?<![A-Za-z0-9]){escaped}(?![A-Za-z0-9])", 0 if case_sensitive else re.I)


class Lexicon:
    def __init__(self, data: dict):
        self.data = data
        self.drugs: dict[str, list[str]] = {cid: entry["synonyms"] for cid, entry in data.get("drugs", {}).items()}
        self.label_source: dict[str, str | None] = {cid: entry.get("label_source") for cid, entry in data.get("drugs", {}).items()}
        self.regimens: dict[str, list[str]] = data.get("regimens", {})
        self.procedures: dict[str, list[str]] = data.get("procedures", {})
        self.requirements = {key: [re.compile(p, re.I) for p in patterns] for key, patterns in data.get("requirements", {}).items()}
        self.conditions = {key: [re.compile(p, re.I) for p in patterns] for key, patterns in data.get("conditions", {}).items()}
        terms: list[tuple[str, list[str], re.Pattern[str]]] = []
        for name, members in self.regimens.items():
            short = len(name) <= 5 and name.isupper()
            terms.append((name, members, _word_pattern(name, case_sensitive=short)))
        for cid, synonyms in self.drugs.items():
            for synonym in synonyms:
                short = len(synonym) <= 3
                terms.append((synonym, [cid], _word_pattern(synonym.upper() if short else synonym, case_sensitive=short)))
        for cid, synonyms in self.procedures.items():
            for synonym in synonyms:
                short = len(synonym) <= 4
                terms.append((synonym, [cid], _word_pattern(synonym.upper() if short else synonym, case_sensitive=short)))
        # Longest first, so "BV-AVD" wins over "AVD" and "major hepatectomy" over "hepatectomy".
        self._terms = sorted(terms, key=lambda item: -len(item[0]))
        self._drug_terms = sorted(
            ((s, cid) for cid, syns in self.drugs.items() for s in syns if len(s) > 3), key=lambda item: -len(item[0])
        )

    @classmethod
    def load(cls, path: str | Path) -> "Lexicon":
        return _load_lexicon(str(Path(path).resolve()))

    @property
    def drug_ids(self) -> set[str]:
        return set(self.drugs)

    def is_systemic(self, concept: str) -> bool:
        return (concept in self.drugs and concept not in NON_ONCOLOGY_DRUGS) or concept in SYSTEMIC_CLASSES

    def match(self, text: str) -> ConceptMatch:
        taken = [False] * len(text)
        found: list[str] = []
        excluded: list[str] = []
        context: list[str] = []
        for _term, members, pattern in self._terms:
            for hit in pattern.finditer(text):
                start, end = hit.span()
                if any(taken[start:end]):
                    continue
                for index in range(start, end):
                    taken[index] = True
                prefix = text[max(0, start - 45) : start]
                if EXCLUSION_CUE.search(prefix):
                    target = excluded
                elif CONTEXT_CUE.search(prefix) or CONTEXT_PREFIX.search(text[max(0, start - 6) : start]):
                    target = context
                else:
                    target = found
                for member in members:
                    if member not in target:
                        target.append(member)
        # An explicit exclusion of a single drug overrides the same drug implied by a regimen ("ABVD without
        # bleomycin"). A direct, non-excluded mention elsewhere in the text still counts as given.
        direct = {m for _t, members, p in self._terms if len(members) == 1 for m in members if p.search(text)}
        found = [c for c in found if not (c in excluded and not self._directly_given(text, c, direct))]
        excluded = [c for c in excluded if c not in found]
        context = [c for c in context if c not in found and c not in excluded]
        return ConceptMatch(concepts=found, excluded=excluded, context=context)

    def _directly_given(self, text: str, concept: str, direct: set[str]) -> bool:
        """True when the concept is named on its own somewhere without an exclusion cue before it."""
        if concept not in direct:
            return False
        for synonym in self.drugs.get(concept, []) + self.procedures.get(concept, []):
            for hit in _word_pattern(synonym, len(synonym) <= 3).finditer(text):
                if not EXCLUSION_CUE.search(text[max(0, hit.start() - 45) : hit.start()]):
                    return True
        return False

    def concepts(self, text: str) -> list[str]:
        return self.match(text).concepts

    def requirement_hits(self, text: str) -> set[str]:
        return {key for key, patterns in self.requirements.items() if any(p.search(text) for p in patterns)}

    def find_conditions(self, text: str) -> tuple[dict[str, str], dict[str, str]]:
        """Return (present, negated): condition -> the sentence that supports or negates it."""
        present: dict[str, str] = {}
        negated: dict[str, str] = {}
        for sentence_match in SENTENCE.finditer(text):
            sentence = sentence_match.group(0)
            for condition, patterns in self.conditions.items():
                for pattern in patterns:
                    for hit in pattern.finditer(sentence):
                        quote = sentence.strip()
                        if is_negated(sentence, hit.start(), hit.end()):
                            negated.setdefault(condition, quote)
                        else:
                            present.setdefault(condition, quote)
            for condition, quote in self._hypersensitivities(sentence).items():
                present.setdefault(condition, quote)
        return present, negated

    def _hypersensitivities(self, sentence: str) -> dict[str, str]:
        found: dict[str, str] = {}
        for trigger in HYPERSENSITIVITY.finditer(sentence):
            if is_negated(sentence, trigger.start(), trigger.end()):
                continue
            window = sentence[max(0, trigger.start() - 40) : trigger.end() + 70]
            lowered = window.lower()
            for synonym, cid in self._drug_terms:
                if _word_pattern(synonym, False).search(window):
                    found.setdefault(f"hypersensitivity:{cid}", sentence.strip())
            if "platinum" in lowered:
                found.setdefault("hypersensitivity:platinum", sentence.strip())
            if "polysorbate" in lowered:
                found.setdefault("hypersensitivity:polysorbate_80", sentence.strip())
            if "castor oil" in lowered or "cremophor" in lowered:
                found.setdefault("hypersensitivity:polyoxyl_35_castor_oil", sentence.strip())
        return found


def is_negated(sentence: str, start: int, end: int) -> bool:
    before = sentence[max(0, start - 60) : start]
    breaks = list(SCOPE_BREAK.finditer(before))
    if breaks:
        before = before[breaks[-1].end() :]
    if NEGATION_BEFORE.search(before):
        return True
    return bool(NEGATION_AFTER.search(sentence[end : end + 40]))


@lru_cache(maxsize=8)
def _load_lexicon(path: str) -> Lexicon:
    return Lexicon(json.loads(Path(path).read_text(encoding="utf-8")))
