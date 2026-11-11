"""Fast checks: each model's defining property, the scoring rules, reconciliation, findings,
the debate map, and that lessons and README agree with the frozen reference run."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from superposition import findings, metrics
from superposition.benchmarks import reconcile
from superposition.models import probes, sae, toy
from superposition.models import transformer as tx
from superposition.training_log import curves

ROOT = Path(__file__).resolve().parent.parent
DEBATE = yaml.safe_load((ROOT / "docs" / "debate.yml").read_text(encoding="utf-8"))


# --- Toy models -------------------------------------------------------------------------------
def test_geometry_of_known_weights():
    """Two orthogonal features and one antipodal pair in 3 dimensions (Elhage et al. 2022)."""
    W = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, -1]], dtype=float)
    g = toy.geometry(W)
    assert g["n_represented"] == 4
    assert np.allclose(g["interference"], [0, 0, 1, 1])
    assert np.allclose(g["dimensionality"], [1, 1, 0.5, 0.5])  # antipodal pair: 1/2 each
    assert g["dims_per_feature"] == pytest.approx(3 / 4)


def test_sample_sparsity_and_range():
    x = toy.sample(20000, 5, 0.1, torch.Generator().manual_seed(0))
    assert float((x > 0).float().mean()) == pytest.approx(0.1, abs=0.01)
    assert 0 <= float(x.min()) and float(x.max()) <= 1


def test_linear_toy_model_has_no_relu():
    m = toy.ToyModel(4, 2, relu=False)
    x = -torch.ones(3, 4)
    assert (m(x) < 0).any() and (toy.ToyModel(4, 2)(x) >= 0).all()


# --- Dictionaries -----------------------------------------------------------------------------
def test_mcc_is_one_for_the_true_dictionary_whatever_the_sign_and_order():
    W = np.random.default_rng(0).normal(size=(5, 8))
    assert metrics.mcc(-W[:, ::-1] * 3, W) == pytest.approx(1.0)


def test_sae_decoder_is_unit_norm_and_topk_keeps_k():
    s = sae.SAE(5, 40, "topk", k=2)
    assert torch.allclose(s.D.norm(dim=0), torch.ones(40), atol=1e-6)
    f = s.encode(torch.randn(16, 5))
    assert int((f != 0).sum(1).max()) <= 2


def test_neuron_dictionary_is_the_identity():
    acts = {"h": np.random.default_rng(0).normal(size=(100, 3)).astype(np.float32), "W": np.eye(3)}
    bundle, _, scores = sae.fit({"kind": "neurons"}, acts, {})
    assert scores["runs"][0]["mcc"] == pytest.approx(1.0)
    assert np.array_equal(sae.encode(bundle, acts["h"]), acts["h"])


# --- Probes -----------------------------------------------------------------------------------
def test_sparse_probe_picks_the_informative_latent():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    z = rng.normal(size=(400, 6))
    z[:, 4] += 3 * y
    assert probes.top_k_by_mean_difference(z, y, 1)[0] == 4
    auc = probes.probe_task((z[:200], y[:200]), {"test": (z[200:], y[200:])}, k=1)
    assert auc["test"] > 0.95


# --- Transformer ------------------------------------------------------------------------------
def test_single_frequency_fve_finds_the_frequency():
    p = 23
    a, b = (g.flatten() for g in np.meshgrid(np.arange(p), np.arange(p), indexing="ij"))
    clean = np.cos(2 * np.pi * 5 * (a + b) / p)  # cos(w(a+b)): degree 2 in one frequency
    mixed = clean + np.cos(2 * np.pi * 9 * (a + b) / p)  # two frequencies
    fve, k = tx.single_frequency_fve(np.stack([clean, mixed], 1), p)
    assert fve[0] == pytest.approx(1.0) and k[0] == 5
    assert fve[1] == pytest.approx(0.5, abs=0.02)


def test_transformer_shapes_and_split():
    tokens, labels, mask = tx.dataset(11, 0.3, seed=0)
    assert tokens.shape == (121, 3) and int(mask.sum()) == 36
    assert torch.equal(labels, (tokens[:, 0] + tokens[:, 1]) % 11)
    logits, neurons = tx.Transformer(11, d=16, heads=4, d_mlp=32)(tokens)
    assert logits.shape == (121, 11) and neurons.shape == (121, 32)


# --- Reconciliation, findings, training log ---------------------------------------------------
def test_reconcile_tolerances():
    m = {"x": 1.02, "x_sd": 0.02, "n_runs": 3}
    assert reconcile(m, {"expected": {"x": 1.0}, "tolerance": 0.05}, True, "m").status[0] == "PASS"
    assert reconcile(m, {"expected": {"x": 1.0}, "tolerance": 0.01}, True, "m").status[0] == "FAIL"
    assert reconcile(m, {"expected": {"x": 1.0}, "tolerance": "2sd"}, True, "m").status[0] == "PASS"
    assert (
        reconcile(m, {"expected": {"x": 1.0}, "tolerance": 0.05}, False, "m")
        .status[0]
        .startswith("SKIPPED")
    )
    assert len(reconcile(m, None, True, "m")) == 0  # no benchmark: no rows, never a false PASS


def test_gaps_real_and_noise():
    rng = np.random.default_rng(0)
    base = rng.normal(1, 0.1, 200)
    t = findings.gaps({"a": base + 0.5, "b": base, "c": base + rng.normal(0, 0.001, 200)})
    row = t[(t.worse == "a") & (t.better == "b")].iloc[0]
    assert row.verdict == findings.REAL and row.gap == pytest.approx(0.5)
    assert (t[t.worse.isin(["b", "c"]) & t.better.isin(["b", "c"])].verdict == findings.NOISE).all()


def test_training_curves_table():
    df = curves({"runs": [{"loss": [3.0, 2.0]}, {"loss": [3.5]}]})
    assert len(df) == 3 and set(df.run) == {0, 1}
    assert len(curves({"x": 1})) == 0


# --- The debate map ---------------------------------------------------------------------------
def test_every_claim_is_sourced_and_labelled():
    for c in DEBATE["claims"]:
        assert c["who"] in DEBATE["sources"], c["id"]
        assert c["status"] in {"established", "interpretation", "open"}, c["id"]
        assert c["quote"].strip() and c["where"].strip(), c["id"]
    ids = {c["id"] for c in DEBATE["claims"]}
    for h in DEBATE["hypotheses"]:
        assert set(h["tests"]) <= ids, h["id"]
        assert h["stage"] in {s["id"] for s in DEBATE["stages"]}, h["id"]


def test_benchmarks_name_their_source():
    conf = yaml.safe_load(
        (ROOT / "conf/base/parameters_benchmarks.yml").read_text(encoding="utf-8")
    )
    for domain, models in conf["benchmarks"].items():
        for name, b in models.items():
            for entry in b if isinstance(b, list) else [b] if b else []:
                assert entry["source"] and entry["expected"], f"{domain}.{name}"
    for name, p in conf["published"].items():
        assert p["verdict"].split(":")[0] in {
            "LIKE-FOR-LIKE",
            "COMPARABLE",
            "NOT REPRODUCIBLE YET",
        }, name


# --- Lessons and README agree with the frozen reference run -----------------------------------
def test_lessons_and_readme_agree_with_reference():
    if not (ROOT / "reference" / "metrics.csv").exists():
        pytest.skip("no frozen reference run yet")
    out = subprocess.run([sys.executable, str(ROOT / "scripts/fill_results.py"), "--check"],
                         capture_output=True, text=True)  # fmt: skip
    assert out.returncode == 0, out.stdout
