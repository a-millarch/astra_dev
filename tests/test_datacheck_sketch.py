"""Numeric summaries and metrics (``astra.datacheck.sketch``).

The summaries are what crosses between environments, so two properties
matter most: two summaries built independently can always be aligned without
losing rows, and no exported cell describes fewer than ``min_cell`` patients.
"""

import numpy as np
import pytest

from astra.datacheck import sketch


def _rng(seed=0):
    return np.random.default_rng(seed)


class TestNumericSummary:
    def test_few_distinct_values_are_kept_exact(self):
        values = _rng().integers(3, 16, 2000)                 # GCS-like
        s = sketch.numeric_summary(values)
        assert s["kind"] == "exact"
        assert sum(c[2] for c in s["cells"]) == 2000
        assert all(c[0] == c[1] for c in s["cells"])           # one value per cell

    def test_continuous_values_use_dyadic_bins_with_open_tails(self):
        s = sketch.numeric_summary(_rng().normal(120, 20, 5000))
        assert s["kind"] == "dyadic"
        assert s["cells"][0][0] is None and s["cells"][-1][1] is None
        width = 2.0 ** s["j"]
        for lo, hi, _ in s["cells"][1:-1]:
            assert lo % width == 0 and hi % width == 0         # anchored at zero

    def test_every_cell_holds_min_cell_patients(self):
        rng = _rng(1)
        values = np.concatenate([rng.normal(100, 10, 400), [900.0, 950.0, 5.0]])  # outliers
        groups = np.arange(len(values))
        s = sketch.numeric_summary(values, groups, min_cell=5)
        assert all(c[2] >= 5 for c in s["cells"])
        assert sum(c[2] for c in s["cells"]) == len(values)

    def test_suppression_counts_patients_not_rows(self):
        """Many rows from three patients must not be exported."""
        values = _rng().normal(80, 5, 300)
        groups = np.repeat([1, 2, 3], 100)
        s = sketch.numeric_summary(values, groups, min_cell=5)
        assert s["kind"] == "suppressed" and s["cells"] == [] and s["n"] is None

    def test_sparse_cells_are_merged_by_distinct_patients(self):
        """A bin with many rows from one patient is merged with a neighbour."""
        rng = _rng(2)
        values = np.concatenate([rng.normal(100, 3, 200), np.full(50, 400.0)])
        groups = np.concatenate([np.arange(200), np.full(50, 999)])  # 400s: one patient
        s = sketch.numeric_summary(values, groups, min_cell=5)
        assert s["cells"][-1][1] is None                              # outlier in open tail
        assert not any(lo is not None and lo >= 300 for lo, _, _ in s["cells"])

    def test_extremes_are_not_exported(self):
        values = np.concatenate([_rng().normal(50, 5, 1000), [12345.0]])
        s = sketch.numeric_summary(values)
        edges = [x for c in s["cells"] for x in c[:2] if x is not None]
        assert max(edges) < 1000

    def test_empty(self):
        assert sketch.numeric_summary([np.nan, np.nan])["kind"] == "empty"


class TestAlign:
    def test_summaries_of_different_resolution_align_without_losing_rows(self):
        big = sketch.numeric_summary(_rng(1).normal(120, 20, 20000))
        small = sketch.numeric_summary(_rng(2).normal(120, 20, 200))
        assert big["j"] < small["j"]                                  # finer vs coarser grid
        r, c, cuts = sketch.align(big, small)
        assert r.sum() == big["n"] and c.sum() == small["n"]
        assert len(cuts) == len(r) - 1 and len(r) >= 5

    def test_coarsening_equals_direct_binning(self):
        """Counts after alignment equal a direct histogram on the shared cuts."""
        a_values, b_values = _rng(3).normal(10, 2, 8000), _rng(4).normal(10, 2, 300)
        a, b = sketch.numeric_summary(a_values), sketch.numeric_summary(b_values)
        r, c, cuts = sketch.align(a, b)
        direct = np.histogram(a_values, bins=[-np.inf] + cuts + [np.inf])[0]
        assert np.array_equal(direct, r)

    def test_exact_and_dyadic_align(self):
        exact = sketch.numeric_summary(_rng(5).integers(0, 12, 3000).astype(float))
        many = np.round(_rng(6).uniform(0, 12, 3000), 2)
        dyadic = sketch.numeric_summary(many)
        assert (exact["kind"], dyadic["kind"]) == ("exact", "dyadic")
        r, c, _ = sketch.align(exact, dyadic)
        assert r.sum() == 3000 and c.sum() == 3000 and len(r) >= 2

    def test_unusable_summary_gives_none(self):
        ok = sketch.numeric_summary(_rng().normal(0, 1, 100))
        assert sketch.align(ok, sketch.numeric_summary([])) is None


class TestMetrics:
    def test_psi_is_symmetric_and_zero_for_equal_shares(self):
        r, c = np.array([10, 40, 30, 20.0]), np.array([25, 30, 25, 20.0])
        assert sketch.psi(r, c) == pytest.approx(sketch.psi(c, r))
        assert sketch.psi(r, r * 3) == pytest.approx(0.0, abs=1e-3)

    def test_same_population_stays_below_noise_floor(self):
        """Calibration: PSI between two samples of one population rarely
        exceeds the floor."""
        exceed = 0
        for seed in range(200):
            rng = _rng(seed)
            a = sketch.numeric_summary(rng.normal(100, 15, 5000))
            b = sketch.numeric_summary(rng.normal(100, 15, 200))
            r, c, _ = sketch.align(a, b)
            exceed += sketch.psi(r, c) > sketch.psi_noise_floor(len(r), 5000, 200, alpha=0.05)
        assert exceed <= 30                                    # nominal 5 %, allow 15 %

    def test_shifted_population_exceeds_noise_floor(self):
        rng = _rng(7)
        a = sketch.numeric_summary(rng.normal(100, 15, 5000))
        b = sketch.numeric_summary(rng.normal(112, 15, 200))
        r, c, _ = sketch.align(a, b)
        assert sketch.psi(r, c) > sketch.psi_noise_floor(len(r), 5000, 200, alpha=0.001)

    def test_quantile_is_within_a_bin_of_the_truth(self):
        values = _rng(8).normal(100, 15, 5000)
        s = sketch.numeric_summary(values)
        assert abs(sketch.quantile(s, 0.5) - np.median(values)) < 2.0 ** s["j"]

    def test_rescale_hint_names_the_unit_factor(self):
        values = np.clip(_rng(9).normal(8.0, 1.2, 4000), 3, 12)
        hint = sketch.rescale_hint(sketch.numeric_summary(values),
                                   sketch.numeric_summary(values[:400] * 1.611))
        assert hint is not None
        k, label = hint
        assert k == pytest.approx(1.611, rel=0.08) and "haemoglobin" in label

    def test_no_rescale_hint_for_same_scale(self):
        rng = _rng(10)
        a = sketch.numeric_summary(rng.normal(8.0, 1.2, 4000))
        b = sketch.numeric_summary(rng.normal(8.1, 1.2, 400))
        assert sketch.rescale_hint(a, b) is None

    def test_circular_shift_recovers_clock_offset(self):
        hours = np.exp(-0.5 * ((np.arange(24) - 17) / 4.0) ** 2) + 0.2
        shift, gain = sketch.circular_shift(hours, np.roll(hours, 2))   # candidate 2 h later
        assert shift == 2 and gain > 0.05
        assert sketch.circular_shift(hours, hours) == (0, 0.0)

    def test_newcombe_interval_covers_zero_for_equal_proportions(self):
        diff, lo, hi = sketch.newcombe_diff(500, 1000, 100, 200)
        assert diff == pytest.approx(0.0) and lo < 0 < hi
        diff, lo, hi = sketch.newcombe_diff(900, 1000, 100, 200)
        assert diff == pytest.approx(-0.4) and hi < 0
