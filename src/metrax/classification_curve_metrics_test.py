# Copyright 2024 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Input-range checks for the binned curve metrics (AUCROC, AUCPR)."""

import warnings

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import metrax
import numpy as np


class CurveMetricRangeTest(parameterized.TestCase):

  @parameterized.parameters(metrax.AUCROC, metrax.AUCPR)
  def test_warns_when_predictions_are_logits(self, metric):
    labels = jnp.array([0, 1, 0, 1])
    logits = jnp.array([-2.0, 3.0, 0.5, 4.0])
    with self.assertWarnsRegex(UserWarning, r'expects predictions in \[0, 1\]'):
      metric.from_model_output(logits, labels)

  @parameterized.parameters(metrax.AUCROC, metrax.AUCPR)
  def test_no_warning_for_probabilities(self, metric):
    labels = jnp.array([0, 1, 0, 1])
    probs = jnp.array([0.1, 0.9, 0.4, 0.8])
    with warnings.catch_warnings():
      warnings.simplefilter('error')
      metric.from_model_output(probs, labels)

  def test_jit_traced_predictions_are_not_checked(self):
    labels = jnp.array([0, 1, 0, 1])

    @jax.jit
    def update(p):
      return metrax.AUCROC.from_model_output(p, labels).compute()

    with warnings.catch_warnings():
      warnings.simplefilter('error')
      update(jnp.array([-2.0, 3.0, 0.5, 4.0]))

  def test_documented_binning_loses_ranking_when_scores_saturate(self):
    """Documents the behaviour described in the AUCROC docstring."""
    rng = np.random.default_rng(0)
    n = 4000
    labels = rng.integers(0, 2, n)
    spread = np.clip(
        0.5 + 0.2 * (labels - 0.5) + 0.25 * rng.standard_normal(n), 0.001, 0.999
    )
    # Same ranking, squeezed into [0.996, 1): every score is in the last bins.
    saturated = 0.996 + 0.004 * spread
    auc_spread = float(
        metrax.AUCROC.from_model_output(
            jnp.asarray(spread, jnp.float32), jnp.asarray(labels)
        ).compute()
    )
    auc_sat = float(
        metrax.AUCROC.from_model_output(
            jnp.asarray(saturated, jnp.float32), jnp.asarray(labels)
        ).compute()
    )
    self.assertGreater(auc_spread, 0.7)
    self.assertLess(auc_sat, 0.6)


if __name__ == '__main__':
  absltest.main()
