"""The shrunk Kuznetsov anchor: reproduces the exploration's leave-one-site-out score, never reads x50 at predict."""

from __future__ import annotations

import dataclasses
import math

import pytest

import blastfrag as bf
from blastfrag.anchored import GRID, ShrunkAnchor, ShrunkAnchorTransfer
from blastfrag.geometry import has_absolute_geometry
from blastfrag.metrics import score
from blastfrag.models import InSituCap, Kuznetsov, KuznetsovTransfer
from blastfrag.splits import leave_one_site_out


@pytest.fixture(scope="module")
def corpus():
    return bf.load_training_corpus()


def _loso(arm_factory, corpus):
    blasts, preds, summaries = [], [], []
    for split in leave_one_site_out(corpus):
        arm = arm_factory().fit(list(split.train))
        blasts += list(split.test)
        preds += arm.predict(list(split.test))
        summaries.append(arm.fit_summary())
    geo = [(b, p) for b, p in zip(blasts, preds) if has_absolute_geometry(b)]
    return blasts, preds, summaries, score([b for b, _ in geo], [p for _, p in geo])


@pytest.fixture(scope="module")
def run(corpus):
    return _loso(ShrunkAnchor, corpus)


def test_published_anchor_reproduces_the_reference_score(run, corpus):
    _, _, _, s = run
    assert s.n_scored == 91
    assert s.r2_identity == pytest.approx(0.469, abs=0.002)
    _, _, _, ref = _loso(lambda: InSituCap(Kuznetsov()), corpus)
    assert ref.r2_identity == pytest.approx(0.352, abs=0.002)


def test_transfer_anchor_reproduces_the_reference_score(corpus):
    _, _, _, s = _loso(ShrunkAnchorTransfer, corpus)
    assert s.n_scored == 91
    assert s.r2_identity == pytest.approx(0.358, abs=0.002)
    _, _, _, ref = _loso(KuznetsovTransfer, corpus)
    assert ref.r2_identity == pytest.approx(0.298, abs=0.002)


def test_miami_abstains_with_a_reason(run):
    blasts, preds, _, _ = run
    miami = [p for b, p in zip(blasts, preds) if b.site == "Miami"]
    assert miami and all(p.x50_m is None and p.abstain_reason for p in miami)


def test_every_prediction_is_at_most_its_block_size(run):
    blasts, preds, _, _ = run
    answered = [(b, p) for b, p in zip(blasts, preds) if p.x50_m is not None]
    assert answered
    assert all(p.x50_m <= b.XB_m + 1e-12 for b, p in answered)


def test_single_blast_equals_batch_of_one_blast_per_site(corpus):
    arm = ShrunkAnchor().fit([b for b in corpus if b.site != "Soma"])
    soma = [b for b in corpus if b.site == "Soma"]
    for b in soma[:3]:
        assert arm.predict_one(b).x50_m == arm.predict([b])[0].x50_m
    mixed = [soma[0], next(b for b in corpus if b.site == "Miami")]
    out = arm.predict(mixed)
    assert [p.blast_id for p in out] == [b.blast_id for b in mixed]
    assert out[0].x50_m == arm.predict_one(soma[0]).x50_m


def test_chosen_w_is_in_the_grid_and_summary_has_a_selection(run):
    _, _, summaries, _ = run
    for s in summaries:
        assert s["w"] in GRID
        assert s["selection"] == f"w={s['w']:g}"
        assert len(s["gamma"]) == 2 and set(s["inner_scores"]) == {f"{w:g}" for w in GRID}


def test_predict_never_reads_the_measured_size(corpus):
    train = [b for b in corpus if b.site != "Soma"]
    test = [b for b in corpus if b.site == "Soma"]
    arm = ShrunkAnchor().fit(train)
    a = [p.x50_m for p in arm.predict(test)]
    b = [p.x50_m for p in arm.predict([dataclasses.replace(t, x50_m=None) for t in test])]
    c = [p.x50_m for p in arm.predict([dataclasses.replace(t, x50_m=9.0) for t in test])]
    assert a == b == c


def test_fewer_than_three_sites_raises(corpus):
    two = [b for b in corpus if b.site in ("Soma", "Reocin")]
    with pytest.raises(ValueError):
        ShrunkAnchor().fit(two)


@pytest.mark.parametrize("cls", [ShrunkAnchor, ShrunkAnchorTransfer])
def test_site_level_anchor_ignores_other_sites_in_the_batch(corpus, cls):
    arm = cls().fit([b for b in corpus if b.site not in ("Soma", "Murgul")])
    soma = [b for b in corpus if b.site == "Soma"]
    murgul = [b for b in corpus if b.site == "Murgul"]
    alone = [p.x50_m for p in arm.predict(soma)]
    mixed = [p.x50_m for p in arm.predict(soma + murgul)][: len(soma)]
    assert alone == mixed


def test_unfitted_arm_abstains(corpus):
    p = ShrunkAnchor().predict_one(corpus[0])
    assert p.x50_m is None and p.abstain_reason


def test_provenance_flags_the_site_constant():
    arm = ShrunkAnchor()
    assert arm.name == "shrunk-anchor" and arm.tier == "statistical" and arm.lane == "live"
    assert arm.provenance()["uses_site_constant"] is True
    t = ShrunkAnchorTransfer()
    assert t.name == "shrunk-anchor-transfer" and t.provenance()["uses_site_constant"] is False
    assert {"shrunk-anchor", "shrunk-anchor-transfer"} <= set(bf.default_arms(include_learned=False))
    assert math.isclose(sum(1 for _ in GRID), 7)
