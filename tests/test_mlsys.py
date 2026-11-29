"""ML system-design code (interview_prep track 07): the lessons hold, and the numbers quoted in
the notes are the numbers the code actually prints."""
import contextlib
import io
import re
from pathlib import Path

import pytest

from conftest import load_script, notes_text

S = load_script("mlsys_from_scratch")

ROOT = Path(__file__).resolve().parents[1]


def _run(demo):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        S.DEMOS[demo]()
    return buf.getvalue()


def test_output_is_deterministic():
    assert _run(3) == _run(3) and _run(9) == _run(9)


def test_leakage_picks_the_wrong_model():
    out = _run(2)
    leaky = re.search(r"leaky .*offline AUC ([\d.]+) -> production AUC ([\d.]+)", out).groups()
    honest = re.search(r"honest .*offline AUC ([\d.]+) -> production AUC ([\d.]+)", out).groups()
    assert float(leaky[0]) > float(honest[0])          # leaky wins offline...
    assert float(leaky[1]) < float(honest[1])          # ...and loses in production


def test_mm1_matches_theory():
    for rho in (0.5, 0.9, 0.99):
        s = S.mm1_stats(rho * 100, 100)
        assert s["W"] == pytest.approx(1 / (100 - rho * 100))
        assert s["L"] == pytest.approx(rho / (1 - rho))     # Little's law


def test_hashing_matches_birthday_theory():
    for buckets in (16_384, 262_144):
        counts = {}
        for i in range(5000):
            b = S.hash_feature(f"user_{i}", buckets); counts[b] = counts.get(b, 0) + 1
        collided = sum(c for c in counts.values() if c > 1) / 5000
        theory = 1 - (1 - 1 / buckets) ** 4999
        assert abs(collided - theory) < 0.03


def test_psi_and_ks():
    import random
    rng = random.Random(0)
    a = [rng.gauss(0, 1) for _ in range(5000)]
    assert S.psi(a, [rng.gauss(0, 1) for _ in range(5000)]) < 0.02
    assert S.psi(a, [rng.gauss(1, 1) for _ in range(5000)]) > 0.25
    from scipy.stats import ks_2samp
    b = [rng.gauss(0.1, 1) for _ in range(3000)]
    d, p = S.ks_statistic(a, b)
    ref = ks_2samp(a, b)
    assert d == pytest.approx(ref.statistic) and p == pytest.approx(ref.pvalue, rel=0.25)


def test_isotonic_calibrator_is_monotone_and_matches_sklearn():
    import random
    from sklearn.isotonic import IsotonicRegression
    rng = random.Random(1)
    p = [rng.random() for _ in range(400)]
    y = [int(rng.random() < q ** 2) for q in p]
    iso = S.IsotonicCalibrator().fit(p, y)
    out = iso.transform(sorted(p))
    assert all(b >= a - 1e-12 for a, b in zip(out, out[1:]))
    ref = IsotonicRegression(out_of_bounds="clip").fit(p, y).predict(sorted(p))
    assert max(abs(a - b) for a, b in zip(out, ref)) < 1e-9


def test_sample_size_formula():
    # textbook value for 10% -> 11% (alpha .05, power .8): ~14,750 per arm
    assert abs(S.sample_size_per_arm(0.10, 0.10) - 14_749) < 5


@pytest.mark.slow
def test_numbers_quoted_in_notes_match_code_output():
    notes = notes_text("ML_System_Design_Notes.md")
    out = "".join(_run(k) for k in sorted(S.DEMOS))
    quoted = ["0.990", "0.876", "0.948", "26.0%", "75.4%", "23.5%", "18.7%", "84.0%",
              "0.828", "0.807", "0.344", "24.4%", "0.795", "2.27", "0.263", "0.299"]
    for q in quoted:
        assert q in notes, f"{q} missing from the notes"
        assert q in out, f"{q} quoted in the notes but not printed by mlsys_from_scratch.py"
