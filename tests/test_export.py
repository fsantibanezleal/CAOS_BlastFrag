"""The portable export, held to the original arms to the last bit.

A browser runs the learned tier from these documents, and its own tests compare against
:func:`predict_portable`. That only means something if the reference agrees with the fitted arm, so
this module checks every exportable arm on every blast the package ships, abstentions included.
"""

from __future__ import annotations

import json
import math

import pytest

import blastfrag as bf
from blastfrag.export import PORTABLE_SCHEMA, PortableError, export_arm, f32, predict_portable
from blastfrag.models import KuznetsovTransfer, RefittedRegression


@pytest.fixture(scope="module")
def corpus():
    return bf.load_training_corpus()


@pytest.fixture(scope="module")
def every_blast(corpus):
    return corpus + bf.load_holdout(protocol="union") + bf.load_field_holdout()


def _agree(arm, document, blasts, *, rel):
    document = json.loads(json.dumps(document))  # what a consumer reads is the serialised form
    worst = 0.0
    for blast in blasts:
        expected = arm.predict_one(blast)
        value, reason = predict_portable(document, blast)
        assert (value is None) == expected.abstained, blast.blast_id
        if value is None:
            assert reason
            continue
        worst = max(worst, abs(value - expected.x50_m) / abs(expected.x50_m))
    assert worst <= rel, worst


def test_the_refitted_power_law_round_trips_exactly(corpus, every_blast):
    arm = RefittedRegression().fit(corpus)
    _agree(arm, export_arm(arm), every_blast, rel=0.0)


@pytest.mark.trains
def test_the_published_network_round_trips(corpus, every_blast):
    from blastfrag.learned import PublishedNeuralNetwork

    arm = PublishedNeuralNetwork(seed=0).fit(corpus)
    document = export_arm(arm)
    assert document["kind"] == "network"
    assert {g["n_hidden"] for g in document["groups"].values()} == {9, 7}
    _agree(arm, document, every_blast, rel=1e-12)


@pytest.mark.parametrize(
    "name, rel",
    [("svr-rbf", 1e-12), ("svr-poly", 1e-12), ("random-forest", 0.0), ("xgboost", 0.0), ("stacking", 0.0)],
)
def test_every_scikit_and_boosting_arm_round_trips(corpus, every_blast, name, rel):
    """Trees agree to the last bit only because the walker rounds inputs, split values and the
    boosting sum to 32 bits, exactly as the libraries do."""
    pytest.importorskip("sklearn")
    pytest.importorskip("xgboost")
    arm = bf.default_arms()[name]().fit(corpus)
    _agree(arm, export_arm(arm), every_blast, rel=rel)


def test_the_transfer_arm_exports_its_rock_factor_fit(corpus):
    arm = KuznetsovTransfer().fit(corpus)
    document = export_arm(arm)
    blast = next(b for b in corpus if b.site == "Murgul")
    value, _ = predict_portable(document, blast)
    assert value == pytest.approx(arm.rock_factor_for(blast.E_GPa), rel=1e-15)
    assert document["rock_factor"]["fit_sites"] == list(arm.fit_sites)


def test_an_unfitted_or_unsupported_arm_is_refused():
    with pytest.raises(PortableError):
        export_arm(RefittedRegression())
    with pytest.raises(PortableError):
        export_arm(bf.Kuznetsov())


def test_every_document_carries_the_schema_and_the_input_order(corpus):
    document = export_arm(RefittedRegression().fit(corpus))
    assert document["schema"] == PORTABLE_SCHEMA
    assert document["features"] == list(bf.FEATURES)
    assert document["plausible_x50_m"] == [0.001, 3.0]
    with pytest.raises(PortableError):
        predict_portable(document | {"schema": "something/else"}, corpus[0])


def test_f32_matches_ieee_single_precision():
    assert f32(0.1) == 0.10000000149011612
    assert f32(1.0) == 1.0
    assert math.isinf(f32(1e39))


# ---------------------------------------------------------------------------------------------
# The four arms added in 0.5.0
# ---------------------------------------------------------------------------------------------

def _held_out(corpus, site="Murgul"):
    return [b for b in corpus if b.site != site], [b for b in corpus if b.site == site]


def test_the_pooled_rock_factor_round_trips_for_a_site_with_no_data(corpus):
    from blastfrag.pooling import PooledRockFactor

    train, held = _held_out(corpus)
    arm = PooledRockFactor().fit(train)
    document = json.loads(json.dumps(export_arm(arm)))
    assert document["kind"] == "pooled-rock-factor"
    blast = next(b for b in held if b.x50_m is not None)
    value, reason = predict_portable(document, blast)
    assert reason is None
    expected = arm.predict_one(blast).detail["rock_factor_median"]
    assert value == pytest.approx(expected, rel=1e-9)


@pytest.mark.trains
def test_the_site_centred_residual_round_trips_and_needs_the_site_mean(corpus):
    from blastfrag.residual import SiteCentredResidual

    train, held = _held_out(corpus)
    arm = SiteCentredResidual().fit(train)
    document = json.loads(json.dumps(export_arm(arm)))
    assert document["kind"] == "site-centred-residual"
    assert document["signs"] == [1, 1, 1, 0, -1, 0]
    predictions = arm.predict(held)
    mean = SiteCentredResidual._site_means(held)["Murgul"]
    checked = 0
    for blast, prediction in zip(held, predictions):
        if prediction.abstained:
            continue
        value, reason = predict_portable(document, blast, site_mean=mean)
        assert reason is None
        d = prediction.detail
        assert value == pytest.approx(math.exp(d["anchor"] + d["correction"]), rel=1e-9)
        checked += 1
    assert checked > 0
    value, reason = predict_portable(document, held[0])
    assert value is None and "site_mean" in reason


@pytest.mark.trains
@pytest.mark.parametrize("name", ["gaussian-process", "quantile-boosting"])
def test_the_interval_arms_round_trip(corpus, every_blast, name):
    pytest.importorskip("sklearn")
    arm = bf.default_arms()[name]().fit(corpus)
    document = export_arm(arm)
    assert document["kind"] == name
    _agree(arm, document, every_blast, rel=1e-9)


def test_the_transfer_note_does_not_use_the_internal_tier_name(corpus):
    document = export_arm(KuznetsovTransfer().fit(corpus))
    assert "classical" not in document["note"].lower()


def test_the_quantile_reader_compares_32_bit_inputs_like_scikit_learn():
    """scikit-learn casts the input to 32 bits before it compares it with a tree's 64-bit threshold.
    An input just above a threshold whose 32-bit rounding is at or below it goes LEFT in the fitted
    model; a reader that compares the 64-bit input sends it right (4 of 3,828 product fixtures, up to
    2.2 percent, before 0.5.1)."""
    threshold = f32(0.1)
    z = threshold + 1e-12
    assert z > threshold and f32(z) <= threshold
    left, right = 0.1, 0.2
    tree = {"left": [1, -1, -1], "right": [2, -1, -1], "feature": [0, 0, 0],
            "t": [threshold, math.log(left), math.log(right)]}
    document = {
        "schema": PORTABLE_SCHEMA, "arm": "quantile-boosting", "kind": "quantile-boosting",
        "standardise": {"mean": [0.0] * 7, "sd": [1.0] * 7}, "levels": [0.5],
        "models": {"0.5": {"init": 0.0, "learning_rate": 1.0, "trees": [tree]}},
        "plausible_x50_m": [0.0, 10.0],
    }
    value, reason = predict_portable(document, [z] + [1.0] * 6)
    assert reason is None
    assert value == pytest.approx(left, rel=1e-12)
