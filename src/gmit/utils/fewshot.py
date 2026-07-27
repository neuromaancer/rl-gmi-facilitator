# src/gmit/utils/fewshot.py
from __future__ import annotations

from typing import Dict, List, Optional


def _from_curated_examples(k: Optional[int]) -> List[Dict[str, str]]:
    """
    Build few-shot pairs from the curated public examples.

    The broader legacy example bank used during development is intentionally not
    included in this public release.
    """
    from data.prompts.curated_examples import CURATED_PAIRS

    pairs = [{"input": inp, "output": out} for inp, out in CURATED_PAIRS]
    if k is not None and k > 0:
        return pairs[: min(k, len(pairs))]
    return pairs


def load_participant_fewshot(style: str, k: Optional[int] = None) -> List[Dict[str, str]]:
    """
    Load participant few-shot pairs for a simulator style.

    Uses the curated 11-example subset (curated_examples.py) for both
    GMIT and DREAM styles.

    k: optional cap on number of examples. Default (None) = use all 11.
    """
    del style  # kept for API symmetry with other loaders

    return _from_curated_examples(k)


def load_fewshot(
    source: str,
    k: Optional[int] = None,
    csv_role: Optional[str] = None,  # kept for future CSV mode; unused here
) -> List[Dict[str, str]]:
    """
    Public loader. For now we support:
        - source == "curated": uses the curated examples shipped with this repo
        - source == "none": returns an empty list

    Always returns a list[dict] with keys: "input", "output".
    """
    source = (source or "").strip().lower()
    if source in ("curated", "curated_examples"):
        return _from_curated_examples(k)
    if source in ("none", "", "off"):
        return []
    raise ValueError(f"Unsupported few-shot source: {source!r}")
