"""Blasts whose paper, or whose log, leaves out the burden, the spacing or the bench height.

:class:`~blastfrag.minehypotheses.MineHypotheses` needs a design term, and that needs the three lengths. When
one is missing it is filled here with one number for the whole mine, from the usual ratios of 139 mines and
quarries, so it moves the level of the design term and nothing between two blasts. The blast carries the
names of what was filled: the method then uses the number in the design term only and never takes it for a
printed input.

At 54 mines whose lengths are known, hiding the bench height changed the score of the predicted size curve
from 0.2153 to 0.2151 (continuous ranked probability score of the logarithm of the size), and hiding the
burden, the spacing and the bench height to 0.2213.
"""

from __future__ import annotations

import math
from dataclasses import replace
from statistics import median
from typing import Mapping, Sequence

from .minehypotheses import blast_from_dimensions
from .types import Blast

__all__ = ["USUAL", "blasts_from_partial_dimensions"]

USUAL: dict[str, float] = {
    "spacing over burden": 1.1538461538461537,
    "bench height over burden": 2.687904430064709,
    "burden over diameter": 27.63157894736842,
    "stemming over burden": 0.8943661971830985,
    "burden_m": 3.8125,
}
"""The median over the mines of the median of each mine."""

_LENGTHS = ("burden_m", "spacing_m", "bench_height_m", "hole_diameter_mm", "stemming_m")


def _given(value: float | None) -> bool:
    return value is not None and math.isfinite(value) and value > 0


def _mine_burden(typical: Mapping[str, float | None]) -> float:
    """One burden for the mine: its own, else from its spacing, else from its hole diameter, else half way in
    logarithms between the usual burden and the one its stemming, or its bench height, would give."""
    if typical["burden_m"]:
        return typical["burden_m"]
    if typical["spacing_m"]:
        return typical["spacing_m"] / USUAL["spacing over burden"]
    if typical["hole_diameter_mm"]:
        return typical["hole_diameter_mm"] / 1000.0 * USUAL["burden over diameter"]
    if typical["stemming_m"]:
        return math.sqrt(USUAL["burden_m"] * typical["stemming_m"] / USUAL["stemming over burden"])
    return math.sqrt(USUAL["burden_m"] * typical["bench_height_m"] / USUAL["bench height over burden"])


def blasts_from_partial_dimensions(designs: Sequence[Mapping[str, object]]) -> list[Blast]:
    """The blasts of ONE mine from whatever lengths each one gives, in order.

    Each design is a mapping with the arguments of :func:`~blastfrag.minehypotheses.blast_from_dimensions`.
    ``powder_factor_kg_m3`` is required; ``burden_m``, ``spacing_m`` and ``bench_height_m`` may be missing or
    ``None``, as long as the mine gives one of them or a hole diameter. Pass the measured blasts and the ones
    to predict together: a missing number is filled once for all of them. What was filled is named in
    ``blast.meta["imputed"]``.

    >>> shot, plan = blasts_from_partial_dimensions([
    ...     {"blast_id": "1", "powder_factor_kg_m3": 0.30, "hole_diameter_mm": 102},
    ...     {"blast_id": "next", "powder_factor_kg_m3": 0.36, "hole_diameter_mm": 102}])
    >>> round(shot.meta["absolute"]["burden_m"], 2), "burden" in shot.meta["imputed"]
    (2.82, True)
    """
    designs = [dict(d) for d in designs]
    if not designs:
        return []
    known = {k: [float(d[k]) for d in designs if _given(d.get(k))] for k in _LENGTHS}
    typical = {k: median(v) if v else None for k, v in known.items()}
    if not any(typical[k] for k in _LENGTHS[:4]):
        raise ValueError("a mine needs its burden, its spacing, its bench height or its hole diameter")
    burden = _mine_burden(typical)
    bench = typical["bench_height_m"] or USUAL["bench height over burden"] * burden
    out = []
    for i, d in enumerate(designs):
        b, s, h = (d.get(k) if _given(d.get(k)) else None for k in _LENGTHS[:3])
        filled = [] if b else ["burden", "B_over_D", "T_over_B"]
        filled += [] if b and s else ["S_over_B"]
        filled += [] if b and h else ["H_over_B"]
        width = b or burden
        blast = blast_from_dimensions(**{
            "blast_id": str(i + 1), **d, "burden_m": width,
            "spacing_m": s or USUAL["spacing over burden"] * width, "bench_height_m": h or bench,
        })
        out.append(replace(blast, meta={**blast.meta, "imputed": tuple(filled)}) if filled else blast)
    return out
