"""Every benchmark arm scored on the fines-counted external sites.

:func:`external_report` scores each arm of :func:`blastfrag.benchmark.default_arms`, the controls ``null`` and
``oracle`` excepted, on the 32 blasts of :func:`blastfrag.datasets.load_fines_counted_sites` and returns one
JSON-ready document (schema ``blastfrag.external/v1``). Each arm is **fitted on the corpus only**, once, and
then asked twice:

``printed``
    each blast as shipped, so an arm that needs a hole diameter reads the one the blast prints
    (:func:`blastfrag.geometry.blast_diameter`);
``withheld``
    copies of the blasts without that diameter, as for a planner who does not know it. Only the arms with a
    row that differs from the ``printed`` case are listed.

For the arms that take ``revealed`` blasts, ``calibration`` reveals every choice of k = 0, 1, 2, 3 blasts of a
site (nothing is drawn at random) and scores the others, beside the mean of the revealed sizes.

The log error of a prediction is ``ln(predicted x50 / measured x50)``: positive means too coarse. The null is
the geometric mean of the corpus sizes. The scores describe how the arms did at five quarries; they test no
method.
"""

from __future__ import annotations

import dataclasses
import inspect
import math
from collections.abc import Sequence
from itertools import combinations

from .benchmark import default_arms
from .datasets import load_fines_counted_sites, load_training_corpus
from .models import Arm
from .sieved import _EXCLUDED, _errors, _mean, _site_block
from .types import Blast, Prediction

__all__ = ["EXTERNAL_SCHEMA", "external_report"]

EXTERNAL_SCHEMA = "blastfrag.external/v1"

_CONTROLS = ("null", "oracle")
_KS = (0, 1, 2, 3)


def _withhold(blast: Blast) -> Blast:
    """A copy of the blast that prints no hole diameter; the blast itself is left as it is."""
    absolute = blast.meta.get("absolute")
    if not isinstance(absolute, dict):
        return blast
    kept = {k: v for k, v in absolute.items() if k != "hole_diameter_mm"}
    return dataclasses.replace(blast, meta={**blast.meta, "absolute": kept})


def _inside(prediction: Prediction, measured: float) -> bool | None:
    if prediction.interval_90_m is None:
        return None
    low, high = prediction.interval_90_m
    return low <= measured <= high


def _row(blast: Blast, prediction: Prediction) -> dict:
    measured = float(blast.x50_m)
    if prediction.abstained:
        return {"blast_id": blast.blast_id, "x50_measured_m": measured, "x50_predicted_m": None,
                "log_error": None, "interval_90_m": None, "reason": prediction.abstain_reason}
    interval = prediction.interval_90_m
    return {"blast_id": blast.blast_id, "x50_measured_m": measured,
            "x50_predicted_m": float(prediction.x50_m), "log_error": math.log(prediction.x50_m / measured),
            "interval_90_m": None if interval is None else [float(v) for v in interval], "reason": None}


def _arm_site(arm: Arm, site: str, blasts: Sequence[Blast]) -> dict:
    predictions = arm.predict(blasts)
    rows = [_row(b, p) for b, p in zip(blasts, predictions)]
    errors = [r["log_error"] for r in rows if r["log_error"] is not None]
    inside = [_inside(p, b.x50_m) for b, p in zip(blasts, predictions) if not p.abstained]
    mean, mae = _errors(errors)
    return {"site": site, "n": len(blasts), "predicted": len(errors), "mean_log_error": mean, "mae_log": mae,
            "coverage_90": _mean([v for v in inside if v is not None]), "blasts": rows}


def _calibration_site(arm: Arm, site: str, blasts: Sequence[Blast], k: int) -> dict:
    errors: list[float] = []
    mean_errors: list[float] = []
    inside: list[bool] = []
    widths: list[float] = []
    choices = 0
    for chosen in combinations(range(len(blasts)), k):
        choices += 1
        revealed = [blasts[i] for i in chosen]
        rest = [b for i, b in enumerate(blasts) if i not in chosen]
        # exp of the mean ln x50 of the revealed blasts, kept as its log
        level = _mean([math.log(b.x50_m) for b in revealed])
        for blast, prediction in zip(rest, arm.predict(rest, revealed=revealed or None)):
            if prediction.abstained:
                continue
            errors.append(math.log(prediction.x50_m / blast.x50_m))
            if level is not None:
                mean_errors.append(abs(level - math.log(blast.x50_m)))
            if prediction.interval_90_m is not None:
                low, high = prediction.interval_90_m
                inside.append(_inside(prediction, blast.x50_m))
                widths.append(math.log(high / low))
    mean, mae = _errors(errors)
    return {"site": site, "choices": choices, "scored": len(errors), "mae_log": mae, "mean_log_error": mean,
            "mae_log_revealed_mean": _mean(mean_errors), "coverage_90": _mean(inside),
            "width_90_ln": _mean(widths)}


def _calibration(arm: Arm, sites: dict[str, list[Blast]]) -> list[dict]:
    by_k = []
    for k in _KS:
        listed = [_calibration_site(arm, site, blasts, k)
                  for site, blasts in sites.items() if len(blasts) >= k + 1]
        by_k.append({
            "k": k,
            "sites": listed,
            "skipped": [site for site, blasts in sites.items() if len(blasts) < k + 1],
            "mean": {key: _mean([s[key] for s in listed if s[key] is not None])
                     for key in ("mae_log", "mae_log_revealed_mean", "coverage_90", "width_90_ln")},
        })
    return by_k


def _case(diameter: str, arms: list[tuple[str, Arm]], sites: dict[str, list[Blast]],
          against: dict | None = None) -> dict:
    """One case; with ``against`` (the other case), only the arms with a row that differs from it."""
    blocks, calibrated = [], []
    before = {} if against is None else {a["arm"]: a["sites"] for a in against["arms"]}
    for name, arm in arms:
        scored = [_arm_site(arm, site, blasts) for site, blasts in sites.items()]
        if against is not None and [s["blasts"] for s in scored] == [s["blasts"] for s in before[name]]:
            continue
        blocks.append({"arm": name, "source": arm.source, "fitted_on": arm.fitted_on, "sites": scored})
        if "revealed" in inspect.signature(arm.predict).parameters and any(s["predicted"] for s in scored):
            calibrated.append({"arm": name, "by_k": _calibration(arm, sites)})
    return {"diameter": diameter, "arms": blocks, "calibration": calibrated}


def _by_site(blasts: Sequence[Blast]) -> dict[str, list[Blast]]:
    out: dict[str, list[Blast]] = {}
    for blast in blasts:
        out.setdefault(blast.site, []).append(blast)
    return out


def external_report(
    external: Sequence[Blast] | None = None,
    corpus: Sequence[Blast] | None = None,
    include_learned: bool = True,
) -> dict:
    """The JSON-ready report of every benchmark arm, fitted on the corpus, on the external sites.

    ``external`` defaults to :func:`load_fines_counted_sites` (every blast needs a measured size) and
    ``corpus`` to :func:`load_training_corpus`; ``include_learned=False`` leaves out the arms that need the
    training stack. The document has the keys ``schema`` (``blastfrag.external/v1``), ``engine_version``,
    ``sites``, ``excluded``, ``null`` and ``cases`` (``printed`` then ``withheld``, each with ``arms`` and
    ``calibration``). It is deterministic, and every float in it is finite or ``None``.
    """
    from . import __version__

    corpus = list(load_training_corpus() if corpus is None else corpus)
    external = list(load_fines_counted_sites() if external is None else external)
    sites = _by_site(external)
    withheld = _by_site([_withhold(b) for b in external])
    arms = []
    for name, make in default_arms(include_learned=include_learned).items():
        if name not in _CONTROLS:
            arms.append((name, make().fit(corpus)))
    printed = _case("printed", arms, sites)
    measured = [math.log(b.x50_m) for b in corpus if b.x50_m is not None]
    null_x50 = math.exp(math.fsum(measured) / len(measured))
    null_sites = []
    for site, blasts in sites.items():
        mean, mae = _errors([math.log(null_x50 / b.x50_m) for b in blasts])
        null_sites.append({"site": site, "mean_log_error": mean, "mae_log": mae})
    return {
        "schema": EXTERNAL_SCHEMA,
        "engine_version": __version__,
        "sites": [_site_block(site, blasts) for site, blasts in sites.items()],
        "excluded": [dict(_EXCLUDED)],
        "null": {"x50_m": null_x50, "sites": null_sites},
        "cases": [printed, _case("withheld", arms, withheld, against=printed)],
    }
