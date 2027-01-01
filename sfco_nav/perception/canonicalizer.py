"""Semantic object label normalization and synonym alignment for SFCo-Nav.

Bridges vocabulary differences between the Slow LLM's imagined object names
(e.g. 'couch', 'round table', 'stairs_1') and Grounding-DINO detections ('sofa', 'table', 'stair').
"""

from __future__ import annotations

import re
from typing import Dict, Iterable, List, Optional, Set

# Default indoor navigation vocabulary covering Matterport3D / HM3D / R2R / REVERIE landmarks.
DEFAULT_INDOOR_OBJECTS: List[str] = [
    "bed",
    "sofa",
    "chair",
    "armchair",
    "table",
    "desk",
    "door",
    "stairs",
    "lamp",
    "pillow",
    "nightstand",
    "cabinet",
    "counter",
    "sink",
    "toilet",
    "bathtub",
    "shower",
    "mirror",
    "tv",
    "window",
    "curtain",
    "plant",
    "vase",
    "picture",
    "shelf",
    "bookshelf",
    "refrigerator",
    "oven",
    "stove",
    "microwave",
    "washing machine",
    "fireplace",
    "rug",
    "bench",
    "stool",
    "wardrobe",
    "dresser",
    "hallway",
    "railing",
    "column",
]

# Canonical synonym map: maps common variants/modifiers to a shared base noun.
DEFAULT_SYNONYMS: Dict[str, str] = {
    "couch": "sofa",
    "settee": "sofa",
    "loveseat": "sofa",
    "divan": "sofa",
    "stair": "stairs",
    "staircase": "stairs",
    "stairway": "stairs",
    "steps": "stairs",
    "step": "stairs",
    "doorway": "door",
    "entrance": "door",
    "exit": "door",
    "gate": "door",
    "portal": "door",
    "television": "tv",
    "monitor": "tv",
    "screen": "tv",
    "tv_monitor": "tv",
    "washbasin": "sink",
    "basin": "sink",
    "lavatory": "toilet",
    "restroom": "toilet",
    "commode": "toilet",
    "wc": "toilet",
    "fridge": "refrigerator",
    "icebox": "refrigerator",
    "carpet": "rug",
    "mat": "rug",
    "cushion": "pillow",
    "throw_pillow": "pillow",
    "bedside_table": "nightstand",
    "night_table": "nightstand",
    "dining_table": "table",
    "coffee_table": "table",
    "round_table": "table",
    "side_table": "table",
    "end_table": "table",
    "kitchen_table": "table",
    "office_chair": "chair",
    "dining_chair": "chair",
    "swivel_chair": "chair",
    "lounge_chair": "armchair",
    "recliner": "armchair",
    "bookcase": "bookshelf",
    "cupboard": "cabinet",
    "closet": "wardrobe",
    "countertop": "counter",
    "kitchen_counter": "counter",
    "island": "counter",
    "painting": "picture",
    "frame": "picture",
    "artwork": "picture",
    "portrait": "picture",
    "photo": "picture",
    "potted_plant": "plant",
    "flowerpot": "plant",
    " houseplant": "plant",
    "drape": "curtain",
    "drapes": "curtain",
    "blinds": "curtain",
    "corridor": "hallway",
    "passage": "hallway",
    "washer": "washing machine",
    "laundry_machine": "washing machine",
    "tub": "bathtub",
    "banister": "railing",
    "handrail": "railing",
    "pillar": "column",
}

_TRAILING_INDEX_RE = re.compile(r"(?:[_\-\s]+\d+)$")
_LEADING_CHOICE_RE = re.compile(r"^[a-zA-Z]\s*[\.\)]\s*")
_ARTICLES_RE = re.compile(r"^(?:the|a|an)\s+")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s_]+")

# Adjectives that often prefix a target noun (e.g. "round table", "wooden door")
_COLOR_SHAPE_ADJECTIVES: Set[str] = {
    "round",
    "square",
    "large",
    "small",
    "big",
    "little",
    "wooden",
    "glass",
    "metal",
    "white",
    "black",
    "brown",
    "red",
    "blue",
    "green",
    "gray",
    "grey",
    "yellow",
    "beige",
    "dark",
    "light",
    "long",
    "short",
    "open",
    "closed",
    "double",
    "single",
    "left",
    "right",
    "front",
    "back",
    "nearest",
    "next",
    "first",
    "second",
    "final",
}


class LabelCanonicalizer:
    """Normalizes free-form object labels into canonical semantic categories."""

    def __init__(
        self,
        extra_synonyms: Optional[Dict[str, str]] = None,
        base_vocabulary: Optional[Iterable[str]] = None,
    ) -> None:
        self.synonyms: Dict[str, str] = dict(DEFAULT_SYNONYMS)
        if extra_synonyms:
            for k, v in extra_synonyms.items():
                self.synonyms[self._clean_raw(k)] = self._clean_raw(v)
        self.base_vocabulary: List[str] = list(base_vocabulary or DEFAULT_INDOOR_OBJECTS)

    @staticmethod
    def _clean_raw(text: str) -> str:
        s = text.strip().lower()
        s = _LEADING_CHOICE_RE.sub("", s)
        s = _ARTICLES_RE.sub("", s)
        s = _TRAILING_INDEX_RE.sub("", s)
        s = _NON_ALNUM_RE.sub(" ", s)
        s = re.sub(r"[\s_]+", " ", s).strip()
        return s

    @staticmethod
    def _singularize(word: str) -> str:
        if word in {"stairs", "glass", "blinds", "clothes"}:
            return word
        if word.endswith("ies") and len(word) > 4:
            return word[:-3] + "y"
        if word.endswith("ches") or word.endswith("shes") or word.endswith("xes"):
            return word[:-2]
        if word.endswith("s") and not word.endswith("ss") and len(word) > 3:
            return word[:-1]
        return word

    def canonicalize(self, label: Optional[str]) -> str:
        """Map any free-form object phrase (e.g. 'A. stairs_1', 'round table') to its canonical noun."""
        if not label:
            return ""
        cleaned = self._clean_raw(label)
        if not cleaned:
            return ""

        underscored = cleaned.replace(" ", "_")
        if underscored in self.synonyms:
            return self.synonyms[underscored]
        if cleaned in self.synonyms:
            return self.synonyms[cleaned]

        tokens = [self._singularize(tok) for tok in cleaned.split()]
        joined = "_".join(tokens)
        if joined in self.synonyms:
            return self.synonyms[joined]
        spaced = " ".join(tokens)
        if spaced in self.synonyms:
            return self.synonyms[spaced]

        # Strip leading descriptive adjectives (e.g., "wooden brown door" -> "door")
        stripped = [t for t in tokens if t not in _COLOR_SHAPE_ADJECTIVES]
        if stripped:
            cand_under = "_".join(stripped)
            if cand_under in self.synonyms:
                return self.synonyms[cand_under]
            cand_space = " ".join(stripped)
            if cand_space in self.synonyms:
                return self.synonyms[cand_space]
            # If the head noun (last token) is a known indoor object or synonym, use it
            head = stripped[-1]
            if head in self.synonyms:
                return self.synonyms[head]
            if head in self.base_vocabulary:
                return head
            return cand_space

        return spaced

    def canonicalize_set(self, labels: Iterable[str]) -> Set[str]:
        out: Set[str] = set()
        for lbl in labels:
            c = self.canonicalize(lbl)
            if c:
                out.add(c)
        return out

    def matches(self, label_a: str, label_b: str) -> bool:
        """Return True iff two labels resolve to the same canonical object."""
        ca = self.canonicalize(label_a)
        cb = self.canonicalize(label_b)
        if not ca or not cb:
            return False
        if ca == cb:
            return True
        # Head-noun fallback (e.g. "conference table" vs "table")
        ha = ca.split()[-1]
        hb = cb.split()[-1]
        return ha == hb

    def build_detection_prompt_list(self, extra_targets: Optional[Iterable[str]] = None) -> List[str]:
        """Construct the open-vocabulary Grounding-DINO class list (base vocabulary U imagined targets)."""
        seen: Set[str] = set()
        ordered: List[str] = []
        for item in self.base_vocabulary:
            c = self.canonicalize(item)
            if c and c not in seen:
                seen.add(c)
                ordered.append(c)
        if extra_targets:
            for item in extra_targets:
                raw_clean = self._clean_raw(item)
                canon = self.canonicalize(item)
                for candidate in (canon, raw_clean):
                    if candidate and candidate not in seen:
                        seen.add(candidate)
                        ordered.append(candidate)
        return ordered
