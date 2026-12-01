"""Core tests: metrics, criteria, mitigation, evidence."""

from __future__ import annotations

import unittest

import numpy as np

from mitigate_your_bias import (
    ARTICLE_MAP,
    METRIC_DEFS,
    compare,
    compute_metrics,
    detect_bias,
    evaluate_thresholds,
    mitigate_and_assess,
    recommend_criterion,
    reweighing,
    to_markdown,
)
from mitigate_your_bias.metrics import _wilson_ci


def _biased_data(n=400, seed=0):
    """Group A gets favorable predictions far more often than group B."""
    rng = np.random.default_rng(seed)
    group = np.where(np.arange(n) % 2 == 0, "A", "B")
    y_true = rng.integers(0, 2, size=n)
    # predictions favor group A: high selection for A, low for B
    y_pred = np.where(group == "A", rng.binomial(1, 0.7, n), rng.binomial(1, 0.2, n))
    return y_pred, y_true, group


class TestMetrics(unittest.TestCase):
    def test_detects_demographic_parity_gap(self):
        y_pred, y_true, group = _biased_data()
        res = compute_metrics(y_pred, group, y_true, attribute_names=["grp"])
        self.assertGreater(res.metrics["demographic_parity_difference"], 0.3)
        self.assertLess(res.metrics["disparate_impact_ratio"], 0.8)  # fails four-fifths
        self.assertEqual(res.worst_group, "grp=B")

    def test_error_metrics_present_with_labels(self):
        y_pred, y_true, group = _biased_data()
        res = compute_metrics(y_pred, group, y_true, attribute_names=["grp"])
        self.assertIn("equalized_odds_difference", res.metrics)
        self.assertIn("accuracy_difference", res.metrics)
        for g in res.by_group:
            self.assertIsNotNone(g.tpr)

    def test_no_labels_only_selection_metrics(self):
        y_pred, _, group = _biased_data()
        res = compute_metrics(y_pred, group, attribute_names=["grp"])
        self.assertIn("demographic_parity_difference", res.metrics)
        self.assertNotIn("equalized_odds_difference", res.metrics)

    def test_intersectional_groups(self):
        n = 200
        rng = np.random.default_rng(1)
        sex = np.where(np.arange(n) % 2 == 0, "M", "F")
        age = np.where(np.arange(n) % 3 == 0, "old", "young")
        y_pred = rng.binomial(1, 0.5, n)
        res = compute_metrics(y_pred, {"sex": sex, "age": age})
        # 2 x 2 = up to 4 intersectional groups
        self.assertLessEqual(len(res.by_group), 4)
        self.assertTrue(all("sex=" in g.group and "age=" in g.group for g in res.by_group))

    def test_perfectly_fair_is_parity(self):
        n = 100
        group = np.where(np.arange(n) % 2 == 0, "A", "B")
        y_pred = np.ones(n, dtype=int)  # everyone selected -> equal rates
        res = compute_metrics(y_pred, group)
        self.assertEqual(res.metrics["demographic_parity_difference"], 0.0)
        self.assertEqual(res.metrics["disparate_impact_ratio"], 1.0)


class TestConfidenceIntervals(unittest.TestCase):
    def test_wilson_ci_bounds_are_sane(self):
        lo, hi = _wilson_ci(7, 10)
        self.assertGreaterEqual(lo, 0.0)
        self.assertLessEqual(hi, 1.0)
        self.assertLessEqual(lo, 0.7)  # contains the point estimate
        self.assertGreaterEqual(hi, 0.7)

    def test_wilson_ci_widens_for_small_groups(self):
        small = _wilson_ci(7, 10)
        large = _wilson_ci(700, 1000)  # same proportion, 100x the data
        self.assertGreater(small[1] - small[0], large[1] - large[0])

    def test_wilson_ci_handles_zero_n_and_extremes(self):
        self.assertIsNone(_wilson_ci(0, 0))
        lo, hi = _wilson_ci(10, 10)  # p = 1.0 must not overflow past [0, 1]
        self.assertLessEqual(hi, 1.0)
        self.assertLess(lo, 1.0)

    def test_group_results_carry_cis_containing_point_estimates(self):
        y_pred, y_true, group = _biased_data()
        res = compute_metrics(y_pred, group, y_true, attribute_names=["grp"])
        eps = 1e-9
        for g in res.by_group:
            ci = g.confidence_intervals
            self.assertIn("selection_rate", ci)
            lo, hi = ci["selection_rate"]
            self.assertLessEqual(lo - eps, g.selection_rate)
            self.assertGreaterEqual(hi + eps, g.selection_rate)
            self.assertTrue(0.0 <= lo <= hi <= 1.0)
            # error-rate CIs present when labels are supplied
            self.assertIn("tpr", ci)

    def test_cis_surface_in_evidence(self):
        y_pred, y_true, group = _biased_data()
        ev = detect_bias(
            y_pred,
            {"grp": group},
            y_true,
            attribute_names=["grp"],
            timestamp="2026-08-24T00:00:00+00:00",
        )
        for g in ev["by_group"]:
            self.assertIn("confidence_intervals", g)
            self.assertIn("selection_rate", g["confidence_intervals"])


class TestNewMetrics(unittest.TestCase):
    def test_calibration_and_average_odds_present(self):
        y_pred, y_true, group = _biased_data()
        res = compute_metrics(y_pred, group, y_true, attribute_names=["grp"])
        self.assertIn("calibration_difference", res.metrics)
        self.assertIn("average_odds_difference", res.metrics)
        self.assertGreaterEqual(res.metrics["calibration_difference"], 0.0)
        for g in res.by_group:
            self.assertIsNotNone(g.base_rate)
            self.assertIsNotNone(g.calibration)

    def test_average_odds_matches_manual_two_group(self):
        # Deterministic 2-group case: verify AOD == 0.5*(dFPR + dTPR) vs reference group.
        y_true = np.array([1, 1, 0, 0, 1, 1, 0, 0])
        group = np.array(["A", "A", "A", "A", "B", "B", "B", "B"])
        # A: TPR=1, FPR=0 ; B: TPR=0.5, FPR=0.5
        y_pred = np.array([1, 1, 0, 0, 1, 0, 1, 0])
        res = compute_metrics(y_pred, group, y_true, attribute_names=["g"], reference_group="g=A")
        # unpriv=B: dFPR=0.5-0=0.5, dTPR=0.5-1=-0.5 -> AOD = 0.5*(0.5 + -0.5) = 0.0
        self.assertAlmostEqual(res.metrics["average_odds_difference"], 0.0, places=4)
        self.assertEqual(res.reference_group, "g=A")

    def test_disparate_impact_is_directional_on_reference(self):
        # B has the lower selection rate; forcing B as the (unusual) reference flips the
        # ratio to >1 (each group vs B), proving DI now uses the reference, not min/max.
        n = 200
        group = np.where(np.arange(n) % 2 == 0, "A", "B")
        y_pred = np.where(group == "A", 1, 0)  # A always selected, B never... use a mix
        rng = np.random.default_rng(5)
        y_pred = np.where(group == "A", rng.binomial(1, 0.8, n), rng.binomial(1, 0.3, n))
        default = compute_metrics(y_pred, group, attribute_names=["g"])
        vs_b = compute_metrics(y_pred, group, attribute_names=["g"], reference_group="g=B")
        self.assertEqual(default.reference_group, "g=A")  # default = highest selection
        self.assertLess(default.metrics["disparate_impact_ratio"], 1.0)
        # relative to the low-selection reference B, the ratio is >= 1
        self.assertGreaterEqual(vs_b.metrics["disparate_impact_ratio"], 1.0)


class TestCriteria(unittest.TestCase):
    def test_punitive_gets_equalized_odds(self):
        rec = recommend_criterion(intervention="punitive")
        self.assertEqual(rec.criterion, "equalized_odds")

    def test_assistive_gets_equal_opportunity(self):
        rec = recommend_criterion(intervention="assistive")
        self.assertEqual(rec.criterion, "equal_opportunity")

    def test_legal_mandate_gets_demographic_parity(self):
        rec = recommend_criterion(legal_context="hiring quota for representation")
        self.assertEqual(rec.criterion, "demographic_parity")

    def test_equal_base_rates_gets_demographic_parity(self):
        # base_rates_differ=False must now be reachable regardless of intervention.
        rec = recommend_criterion(intervention="assistive", base_rates_differ=False)
        self.assertEqual(rec.criterion, "demographic_parity")

    def test_quality_of_service_gets_equalized_odds(self):
        # harm_type is now a live parameter, not dead.
        rec = recommend_criterion(harm_type="quality_of_service", intervention="assistive")
        self.assertEqual(rec.criterion, "equalized_odds")
        self.assertIn("quality", rec.rationale.lower())

    def test_allocative_punitive_vs_assistive_branches(self):
        self.assertEqual(
            recommend_criterion(harm_type="allocative", intervention="punitive").criterion,
            "equalized_odds",
        )
        self.assertEqual(
            recommend_criterion(harm_type="allocative", intervention="assistive").criterion,
            "equal_opportunity",
        )

    def test_thresholds_four_fifths(self):
        ev = evaluate_thresholds({"disparate_impact_ratio": 0.75})
        self.assertFalse(ev["disparate_impact_ratio"]["passed"])
        ev2 = evaluate_thresholds({"disparate_impact_ratio": 0.85})
        self.assertTrue(ev2["disparate_impact_ratio"]["passed"])

    def test_average_odds_threshold_uses_magnitude(self):
        # a large negative AOD must FAIL (unfair in the other direction).
        ev = evaluate_thresholds({"average_odds_difference": -0.4})
        self.assertFalse(ev["average_odds_difference"]["passed"])
        ev2 = evaluate_thresholds({"average_odds_difference": 0.05})
        self.assertTrue(ev2["average_odds_difference"]["passed"])


class TestMitigation(unittest.TestCase):
    def test_reweighing_shapes_and_balances(self):
        y_pred, y_true, group = _biased_data()
        mr = reweighing(y_true, group, attribute_names=["grp"])
        self.assertEqual(len(mr.sample_weight), len(y_true))
        self.assertEqual(mr.stage, "preprocessing")
        # weights should not be all ones on imbalanced data
        self.assertGreater(mr.sample_weight.std(), 0.0)

    def test_reweighing_improves_parity_after_refit(self):
        from sklearn.linear_model import LogisticRegression

        rng = np.random.default_rng(3)
        n = 800
        group = np.where(np.arange(n) % 2 == 0, 0, 1)
        # label correlated with group -> a naive model discriminates
        y = ((group == 0).astype(int) + rng.binomial(1, 0.3, n) >= 1).astype(int)
        X = np.column_stack([group, rng.normal(size=n)])
        base = LogisticRegression().fit(X, y)
        before = compute_metrics(base.predict(X), group, y, attribute_names=["g"])
        w = reweighing(y, group, attribute_names=["g"]).sample_weight
        fair = LogisticRegression().fit(X, y, sample_weight=w)
        after = compute_metrics(fair.predict(X), group, y, attribute_names=["g"])
        cmp = compare(before, after)
        self.assertIn("demographic_parity_difference", cmp)
        # reweighing should not worsen demographic parity
        self.assertLessEqual(
            after.metrics["demographic_parity_difference"],
            before.metrics["demographic_parity_difference"] + 1e-9,
        )


class TestEvidence(unittest.TestCase):
    def test_evidence_is_article_tagged_and_reproducible(self):
        y_pred, y_true, group = _biased_data()
        ev = detect_bias(
            y_pred,
            {"grp": group},
            y_true,
            attribute_names=["grp"],
            intervention="assistive",
            model_id="m1",
            dataset_id="d1",
            seed=42,
            timestamp="2026-08-24T00:00:00+00:00",
        )
        self.assertEqual(ev["subject"]["model_id"], "m1")
        self.assertEqual(ev["reproducibility"]["seed"], 42)
        self.assertNotEqual(ev["reproducibility"]["data_hash"], "unspecified")
        self.assertEqual(ev["generated_at"], "2026-08-24T00:00:00+00:00")
        # every metric carries article tags + a citation
        for m in ev["metrics"]:
            self.assertTrue(m["aiact_articles"])
            self.assertTrue(m["citation"])
        # exactly one primary criterion flagged
        self.assertEqual(sum(1 for m in ev["metrics"] if m["is_primary_criterion"]), 1)

    def test_baseline_deltas(self):
        y_pred, y_true, group = _biased_data()
        baseline = {"demographic_parity_difference": 0.9}
        ev = detect_bias(
            y_pred,
            {"grp": group},
            y_true,
            attribute_names=["grp"],
            baseline_metrics=baseline,
            timestamp="2026-08-24T00:00:00+00:00",
        )
        dpd = next(m for m in ev["metrics"] if m["metric"] == "demographic_parity_difference")
        self.assertIn("delta", dpd)
        self.assertEqual(dpd["baseline_value"], 0.9)

    def test_markdown_renders(self):
        y_pred, y_true, group = _biased_data()
        ev = detect_bias(
            y_pred,
            {"grp": group},
            y_true,
            attribute_names=["grp"],
            timestamp="2026-08-24T00:00:00+00:00",
        )
        md = to_markdown(ev)
        self.assertIn("Fairness evidence report", md)
        self.assertIn("| Metric |", md)


class TestArticleMapUnification(unittest.TestCase):
    def test_article_map_derives_from_metric_defs(self):
        # single source of truth: ARTICLE_MAP must equal the aiact tags in METRIC_DEFS.
        expected = {
            name: list(defn["aiact"]) for name, defn in METRIC_DEFS.items() if defn.get("aiact")
        }
        self.assertEqual(ARTICLE_MAP, expected)
        # and every reported metric has a tag
        for name in (
            "demographic_parity_difference",
            "average_odds_difference",
            "calibration_difference",
        ):
            self.assertIn(name, ARTICLE_MAP)


class TestMitigateAndAssess(unittest.TestCase):
    def _fit_data(self):
        from sklearn.linear_model import LogisticRegression

        rng = np.random.default_rng(7)
        n = 800
        group = np.where(np.arange(n) % 2 == 0, 0, 1)
        y = ((group == 0).astype(int) + rng.binomial(1, 0.3, n) >= 1).astype(int)
        X = np.column_stack([group, rng.normal(size=n)])
        return LogisticRegression(max_iter=1000), X, y, group

    def test_reweighing_orchestration_populates_deltas_and_tradeoff(self):
        est, X, y, group = self._fit_data()
        out = mitigate_and_assess(
            est,
            X,
            y,
            group,
            base_rates_differ=False,
            attribute_names=["g"],
            model_id="m1",
            timestamp="2026-08-24T00:00:00+00:00",
        )
        # structure
        self.assertEqual(out["mitigation"]["method"], "reweighing")
        self.assertEqual(out["mitigation"]["stage"], "preprocessing")
        self.assertIn("accuracy_tradeoff", out)
        self.assertIn("delta", out["accuracy_tradeoff"])
        self.assertIn("demographic_parity_difference", out["before_after"])
        # evidence carries baseline deltas (before/after) automatically
        dpd = next(
            m for m in out["evidence"]["metrics"] if m["metric"] == "demographic_parity_difference"
        )
        self.assertIn("delta", dpd)
        self.assertIn("baseline_value", dpd)
        # reweighing should not worsen demographic parity
        ba = out["before_after"]["demographic_parity_difference"]
        self.assertLessEqual(ba["after"], ba["before"] + 1e-9)


class TestReproducibilityHash(unittest.TestCase):
    def test_hash_depends_on_sensitive_features(self):

        y_pred, y_true, group = _biased_data()
        other = np.where(np.arange(len(group)) % 3 == 0, "X", "Y")
        h1 = detect_bias(y_pred, {"grp": group}, y_true, attribute_names=["grp"], timestamp="t")[
            "reproducibility"
        ]["data_hash"]
        h2 = detect_bias(y_pred, {"grp": other}, y_true, attribute_names=["grp"], timestamp="t")[
            "reproducibility"
        ]["data_hash"]
        self.assertNotEqual(h1, "unspecified")
        # different group assignment -> different audit hash
        self.assertNotEqual(h1, h2)


if __name__ == "__main__":
    unittest.main()
