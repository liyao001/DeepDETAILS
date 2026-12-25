import argparse
import unittest

import numpy as np

from deepdetails.cli import _preflight_parser
from deepdetails.helper.preflight import (
    _fit_nb,
    _nb_loglik,
    _rescue_stuck,
    PREFLIGHT_MIN_FRACTION_DEFAULTS,
    count_based_diagnose,
)


def _mixture(weights, depth=20.0, n_per_type=300, seed=0):
    """Signature matrix and an overdispersed bulk mixed from its columns"""
    rng = np.random.default_rng(seed)
    k = len(weights)
    signatures = rng.lognormal(mean=0.0, sigma=0.8, size=(n_per_type * k, k))
    for i in range(k):
        signatures[i * n_per_type : (i + 1) * n_per_type, i] *= 15.0
    weights = np.asarray(weights, dtype=float)
    mu = signatures @ (weights / weights.sum())
    bulk = rng.poisson(depth * mu / mu.mean() * rng.lognormal(0.0, 0.5, size=len(mu)))
    return signatures, bulk


class PreflightTestCase(unittest.TestCase):
    def _excluded(self, weights, **kwargs):
        return count_based_diagnose(
            *_mixture(weights, **kwargs), tuple(range(len(weights)))
        )

    def test_keeps_all_present_types(self):
        for k in (3, 5, 10):
            for dominant in (1, 6, 16):
                with self.subTest(k=k, dominant=dominant):
                    self.assertEqual(self._excluded([dominant] + [1] * (k - 1)), set())

    def test_excludes_absent_type(self):
        for k in (3, 5, 10):
            for dominant in (1, 6, 16):
                with self.subTest(k=k, dominant=dominant):
                    self.assertEqual(
                        self._excluded([dominant] + [1] * (k - 2) + [0]), {k - 1}
                    )

    def test_shallow_bulk(self):
        self.assertEqual(self._excluded([1, 1, 1, 1, 0], depth=0.5), {4})

    def test_empty_bulk_keeps_everything(self):
        signatures, bulk = _mixture([1, 1, 1])
        self.assertEqual(
            count_based_diagnose(signatures, np.zeros_like(bulk), ("a", "b", "c")),
            set(),
        )

    def _fit_with_stuck(self, weights, stuck):
        """Fit a mixture, then pin cluster `stuck` to the lower bound"""
        signatures, bulk = _mixture(weights)
        bulk = bulk.astype(float)
        n_regions, k = signatures.shape
        X = np.column_stack([signatures, np.ones(n_regions)])
        region_weights = np.ones(n_regions)
        start = np.append(np.full(k + 1, np.log(bulk.mean() / X.sum(1).mean())), 0.0)
        theta = _fit_nb(X, bulk, start, region_weights)
        theta[stuck] = -17.0
        # a refit from here cannot move the pinned weight
        theta = _fit_nb(X, bulk, theta, region_weights)
        return X, bulk, theta, region_weights, k

    def _weighted_ll(self, X, bulk, theta, region_weights):
        return (
            region_weights * _nb_loglik(X, bulk, np.exp(theta[:-1]), theta[-1])
        ).sum()

    def test_rescue_lifts_stuck_present_type(self):
        X, bulk, theta, region_weights, k = self._fit_with_stuck([6, 1, 1, 1], stuck=3)
        self.assertLess(theta[3], -15.0)
        rescued = _rescue_stuck(X, bulk, theta, region_weights, k)
        fractions = np.exp(rescued[:k]) / np.exp(rescued[:k]).sum()
        self.assertGreater(fractions[3], 0.05)
        self.assertGreater(
            self._weighted_ll(X, bulk, rescued, region_weights),
            self._weighted_ll(X, bulk, theta, region_weights),
        )

    def test_rescue_leaves_absent_type_near_zero(self):
        X, bulk, theta, region_weights, k = self._fit_with_stuck([6, 1, 1, 0], stuck=3)
        rescued = _rescue_stuck(X, bulk, theta, region_weights, k)
        fractions = np.exp(rescued[:k]) / np.exp(rescued[:k]).sum()
        self.assertLess(fractions[3], 0.005)

    def test_rescue_without_stuck_weights_is_a_no_op(self):
        X, bulk, theta, region_weights, k = self._fit_with_stuck([1, 1, 1], stuck=[])
        np.testing.assert_array_equal(
            _rescue_stuck(X, bulk, theta, region_weights, k), theta
        )

    def test_cli_defaults(self):
        parser = argparse.ArgumentParser()
        _preflight_parser(parser)
        args = parser.parse_args([])
        self.assertEqual(args.preflight_method, "count")
        self.assertEqual(args.preflight_min_evidence, 3.5)
        # left unset so preflight_check can pick the per-method default
        self.assertIsNone(args.preflight_min_fraction)
        self.assertEqual(PREFLIGHT_MIN_FRACTION_DEFAULTS, {"count": 0.03, "nusvr": 0.035})

    def test_cli_preflight_cutoff_is_an_alias(self):
        parser = argparse.ArgumentParser()
        _preflight_parser(parser)
        for flag in ("--preflight-min-fraction", "--preflight-cutoff"):
            args = parser.parse_args([flag, "0.05"])
            self.assertEqual(args.preflight_min_fraction, 0.05)
            self.assertFalse(hasattr(args, "preflight_cutoff"))


class PrepareDatasetPreflightAliasTestCase(unittest.TestCase):
    # both calls stop at the first input check, right after the alias is resolved
    _required = dict(
        regions=[], bulk_pl="", save_to=".", chrom_size="", genome_fa=""
    )

    def test_conflicting_values_are_rejected(self):
        from deepdetails.protocols import prepare_dataset

        with self.assertRaisesRegex(ValueError, "alias of preflight_min_fraction"):
            prepare_dataset(
                **self._required, preflight_cutoff=0.1, preflight_min_fraction=0.2
            )

    def test_preflight_cutoff_warns_as_deprecated(self):
        from deepdetails.protocols import prepare_dataset

        with self.assertWarns(DeprecationWarning):
            with self.assertRaisesRegex(ValueError, "accessibility or fragments"):
                prepare_dataset(**self._required, preflight_cutoff=0.1)


if __name__ == "__main__":
    unittest.main()
