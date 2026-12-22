"""The two published sieve-fitted models, scored on the corpus and on the external fines-counted sites.

:func:`sieved_report` runs ``fan-energy-2023`` (its three variants, :class:`blastfrag.models.FanEnergy2023`)
and ``xp-frag-2017`` (:class:`blastfrag.models.XpFrag2017`) on the 97-blast corpus and on the 32 blasts of
:func:`blastfrag.datasets.load_fines_counted_sites`, next to the corpus-mean null, and returns one JSON-ready
document (schema ``blastfrag.sieved/v1``).

Nothing is fitted here and nothing is reimplemented: every predicted size, curve and abstention reason is
the arm class's own output, so the report and the arms cannot drift apart. On the corpus the arms abstain on
every blast (it prints none of the rock, delay and energy inputs), so the corpus block reports coverage, not
an error. On the external sites a site where an arm predicts nothing reports ``predicted`` 0 and ``None``
errors, never a number. The fan model was fitted on every one of these sites and xP-frag on all but El Aljibe,
so a score on a fitted site is a reference and not a test; each site block says which it is (``in_fit``).

The log error of a prediction is ``ln(predicted x50 / measured x50)``: positive means the model predicts too
coarse. The browser port of the two models checks itself against ``fixtures``, which carry the inputs, the
``x50`` and the whole size curve the arm returns for them.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from .datasets import load_fines_counted_sites, load_training_corpus
from .fanmodel import FAN_ENERGY_INPUTS
from .models import Arm, FanEnergy2023, XpFrag2017
from .types import Blast
from .xpfrag import XP_FRAG_INPUTS

__all__ = ["SIEVED_SCHEMA", "sieved_report"]

SIEVED_SCHEMA = "blastfrag.sieved/v1"

_FAN_DOI = "10.1007/s00603-023-03496-9"
_XP_DOI = "10.1007/s00603-016-1131-9"
_LICENCE = "CC BY 4.0"

_EXCLUDED = {
    "site": "Zhenjiang",
    "doi": "10.11660/slfdxb.20200110",
    "reason": "its source (Wang and Zhu 2020, five sieved blasts) prints no licence line, so its rows are "
              "not shipped",
}

# The sample blast of the xP-frag paper's Table 9: energy factor 1.0 MJ/m3, vertical holes, at two delays.
_TABLE_9 = {
    "burden_m": 3.0, "spacing_m": 3.2, "bench_height_m": 10.0, "joint_spacing_m": 0.5,
    "joint_orientation_index": 20.0, "total_energy_factor_MJ_m3": 1.0, "p_wave_velocity_m_s": 4000.0,
    "ucs_MPa": 100.0, "youngs_modulus_GPa": 25.0, "hole_inclination_deg": 0.0,
}
_FIXTURE_BLASTS = ("EA18-B1", "EA22-B8")


def _arms() -> list[tuple[Arm, str, tuple[str, ...], str | None]]:
    """Arm, its paper's DOI, its input keys and its variant, in the order of the document."""
    fan = [(FanEnergy2023(v), _FAN_DOI, FAN_ENERGY_INPUTS, v) for v in ("par-12", "par-13", "par-14")]
    return [*fan, (XpFrag2017(), _XP_DOI, XP_FRAG_INPUTS, None)]


def _mean(values: Sequence[float]) -> float | None:
    return float(math.fsum(values) / len(values)) if values else None


def _errors(errors: Sequence[float]) -> tuple[float | None, float | None]:
    return _mean(errors), _mean([abs(e) for e in errors])


def _block_corpus(arm: Arm, corpus: Sequence[Blast]) -> dict:
    predictions = arm.predict(corpus)
    missing: dict[str, int] = {}
    for blast in corpus:
        for key in arm._inputs(blast)[1]:  # the arm's own list of inputs it could not read
            missing[key] = missing.get(key, 0) + 1
    predicted = sum(1 for p in predictions if not p.abstained)
    return {"n": len(corpus), "predicted": predicted, "abstained": len(corpus) - predicted,
            "missing_inputs": missing}


def _block_site(arm: Arm, site: str, blasts: Sequence[Blast]) -> dict:
    rows, errors = [], []
    for blast, prediction in zip(blasts, arm.predict(blasts)):
        measured = float(blast.x50_m)
        if prediction.abstained:
            rows.append({"blast_id": blast.blast_id, "x50_measured_m": measured, "x50_predicted_m": None,
                         "log_error": None, "reason": prediction.abstain_reason})
            continue
        error = math.log(prediction.x50_m / measured)
        errors.append(error)
        rows.append({"blast_id": blast.blast_id, "x50_measured_m": measured,
                     "x50_predicted_m": float(prediction.x50_m), "log_error": error, "reason": None})
    mean, mae = _errors(errors)
    return {"site": site, "in_fit": _in_fit(arm, blasts), "n": len(blasts), "predicted": len(errors),
            "mean_log_error": mean, "mae_log": mae, "blasts": rows}


def _in_fit(arm: Arm, blasts: Sequence[Blast]) -> bool | None:
    flags = {bool(b.meta.get("in_fit", {}).get(arm.name)) for b in blasts if "in_fit" in b.meta}
    return flags.pop() if len(flags) == 1 else None


def _site_block(site: str, blasts: Sequence[Blast]) -> dict:
    derived: dict[str, list[str]] = {}
    for blast in blasts:
        for field, rule in blast.meta.get("derived", {}).items():
            if rule not in derived.setdefault(field, []):
                derived[field].append(rule)
    first = blasts[0].meta
    return {"site": site, "n": len(blasts), "doi": first.get("doi"), "licence": first.get("licence"),
            "measurement": first.get("measurement"),
            "derived": {field: " | ".join(rules) for field, rules in derived.items()}}


def _fixture(name: str, arm: Arm, variant: str | None, inputs: tuple[str, ...], meta: dict,
             blast_id: str) -> dict:
    keys = [*inputs, getattr(arm, "ENERGY_FACTOR_KEY", "")]
    carried = {k: float(meta[k]) for k in keys if k in meta}
    probe = Blast(blast_id=blast_id, site="fixture", S_over_B=1.0, H_over_B=1.0, B_over_D=1.0, T_over_B=1.0,
                  Pf_kg_m3=1.0, XB_m=1.0, E_GPa=float("nan"), x50_m=None, meta=dict(carried))
    prediction = arm.predict_one(probe)
    if prediction.abstained:
        raise ValueError(f"fixture {name} abstains: {prediction.abstain_reason}")
    curve = prediction.detail["curve"]
    return {"name": name, "arm": arm.name, "variant": variant, "meta": carried,
            "x50_m": float(prediction.x50_m),
            "curve": {"P": [float(p) for p in curve["P"]], "x_m": [float(x) for x in curve["x_m"]]}}


def _fixtures(arms) -> list[dict]:
    by_id = {b.blast_id: b for b in load_fines_counted_sites()}
    out = []
    xp = next(a for a in arms if a[3] is None)
    for delay in (0, 30):
        out.append(_fixture(f"xp-frag-2017-table-9-delay-{delay}", xp[0], None, xp[2],
                            {**_TABLE_9, "in_row_delay_ms": float(delay)}, f"table-9-delay-{delay}"))
    for bid in _FIXTURE_BLASTS:
        for arm, _doi, inputs, variant in arms:
            name = f"{arm.name}-{variant}-{bid}" if variant else f"{arm.name}-{bid}"
            out.append(_fixture(name, arm, variant, inputs, by_id[bid].meta, bid))
    return out


def sieved_report(corpus: Sequence[Blast] | None = None, external: Sequence[Blast] | None = None) -> dict:
    """The JSON-ready report of the published sieve-fitted arms on the corpus and the external sites.

    ``corpus`` defaults to :func:`load_training_corpus` and ``external`` to :func:`load_fines_counted_sites`.
    The document has the keys ``schema`` (``blastfrag.sieved/v1``), ``engine_version``, ``sites``,
    ``excluded`` (the fines-counted sites not shipped, each with its reason), ``arms`` (the three variants of
    ``fan-energy-2023`` then ``xp-frag-2017``), ``null`` (the corpus-mean size and its
    error per site) and ``fixtures`` (inputs, ``x50`` and curve for the port to check itself against, always
    on the shipped sites). It is deterministic, and every float in it is finite or ``None``.
    """
    from . import __version__

    corpus = list(load_training_corpus() if corpus is None else corpus)
    external = list(load_fines_counted_sites() if external is None else external)
    sites: dict[str, list[Blast]] = {}
    for blast in external:
        sites.setdefault(blast.site, []).append(blast)
    arms = _arms()
    arm_blocks = []
    for arm, doi, inputs, variant in arms:
        arm_blocks.append({
            "arm": arm.name, "variant": variant, "source": arm.source, "doi": doi, "licence": _LICENCE,
            "fitted_on": arm.fitted_on, "inputs": list(inputs), "corpus": _block_corpus(arm, corpus),
            "sites": [_block_site(arm, site, blasts) for site, blasts in sites.items()],
        })
    measured = [math.log(b.x50_m) for b in corpus if b.x50_m is not None]
    null_x50 = math.exp(math.fsum(measured) / len(measured))
    null_sites = []
    for site, blasts in sites.items():
        mean, mae = _errors([math.log(null_x50 / b.x50_m) for b in blasts])
        null_sites.append({"site": site, "mean_log_error": mean, "mae_log": mae})
    return {
        "schema": SIEVED_SCHEMA,
        "engine_version": __version__,
        "sites": [_site_block(site, blasts) for site, blasts in sites.items()],
        "excluded": [dict(_EXCLUDED)],
        "arms": arm_blocks,
        "null": {"x50_m": null_x50, "sites": null_sites},
        "fixtures": _fixtures(arms),
    }
