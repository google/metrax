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

"""A collection of different metrics for classification models."""

from clu import metrics as clu_metrics
import flax
import jax
import jax.numpy as jnp
from metrax import base


def _validate_num_thresholds(num_thresholds: int) -> None:
  if num_thresholds < 2:
    raise ValueError(
        f'num_thresholds must be at least 2, but got {num_thresholds}.'
    )


def _default_threshold(num_thresholds: int) -> jax.Array:
  """Returns evenly distributed `num_thresholds` between 0.0 and 1.0.

  Args:
    num_thresholds: The number of thresholds to return.

  Returns:
    Evently distributed `num_thresholds` between 0.0 and 1.0.
  """
  _validate_num_thresholds(num_thresholds)
  epsilon = 1e-5
  thresholds = jnp.arange(num_thresholds, dtype=jnp.float32) / (
      num_thresholds - 1
  )
  thresholds = thresholds.at[0].set(-epsilon)
  thresholds = thresholds.at[-1].set(1.0 + epsilon)
  return thresholds


def _apply_sample_weights(
    sample_weights: jax.Array | None,
    correct: jax.Array,
    count: jax.Array,
) -> tuple[jax.Array, jax.Array]:
  """Applies sample weights to correct and count arrays."""
  if sample_weights is not None:
    if (
        sample_weights.ndim == correct.ndim + 1
        and sample_weights.shape[-1] == 1
    ):
      sample_weights = jnp.squeeze(sample_weights, axis=-1)
    elif correct.ndim == sample_weights.ndim + 1 and correct.shape[-1] == 1:
      correct = jnp.squeeze(correct, axis=-1)
      count = jnp.squeeze(count, axis=-1)
    correct = correct * sample_weights
    count = count * sample_weights
  return correct, count


def _squeeze_mismatching_trailing_ones(
    predictions: jax.Array, labels: jax.Array
) -> tuple[jax.Array, jax.Array]:
  """Squeezes mismatching trailing ones from predictions and labels."""
  if predictions.ndim < labels.ndim and labels.shape[-1] == 1:
    labels = jnp.squeeze(labels, axis=-1)
  elif labels.ndim < predictions.ndim and predictions.shape[-1] == 1:
    predictions = jnp.squeeze(predictions, axis=-1)
  return predictions, labels


def _in_top_k(targets: jax.Array, predictions: jax.Array, k: int) -> jax.Array:
  """Returns a boolean array indicating whether `targets` are in the top `k`."""
  if predictions.shape[-1] < k:
    raise ValueError(
        f'Number of classes in `predictions` ({predictions.shape[-1]}) must be'
        f' at least `k` ({k}).'
    )
  preds_at_label = jnp.take_along_axis(predictions, targets, axis=-1)
  preds_at_label = jnp.where(
      jnp.isnan(preds_at_label), -jnp.inf, preds_at_label
  )
  rank = 1 + jnp.sum(jnp.greater(predictions, preds_at_label), axis=-1)
  return jnp.less_equal(rank, k)


@flax.struct.dataclass
class Accuracy(base.Average):
  r"""Computes accuracy, the frequency with which `predictions` match `labels`.

  This metric calculates the proportion of correct predictions by comparing
  `predictions` and `labels` element-wise. It is the ratio of the sum of
  weighted correct predictions to the sum of all corresponding weights.
  If no `sample_weights` are provided, weights default to 1 for each element.

  The calculation is as follows:

  .. math::
      \text{Accuracy} = \frac{\sum (\text{weight} \times \text{correct})}{\sum
      \text{weight}}

  where `correct` is 1 if `prediction == label` for an element, and 0 otherwise.
  `weight` is the `sample_weight` for that element, or 1 if no weights are
  given.
  """

  @classmethod
  def from_model_output(  # pyrefly: ignore[bad-override]
      cls,
      predictions: jax.Array,
      labels: jax.Array,
      sample_weights: jax.Array | None = None,
  ) -> 'Accuracy':
    """Updates the metric state with new `predictions` and `labels`.

    This method computes element-wise equality between `predictions` and
    `labels`. A single mismatching trailing unit dimension is aligned before
    comparison. The result of this comparison (a boolean array, treated as 1 for
    True and 0 for False) is then used to update the metric's `total` and
    `count`.

    Args:
      predictions: JAX array of predicted values. Expected to have a shape
        compatible with `labels` for element-wise comparison (e.g.,
        `(batch_size,)`, `(batch_size, num_classes)`, `(batch_size,
        sequence_length, num_features)`).
      labels: JAX array of true values. Expected to have a shape compatible with
        `predictions` for element-wise comparison.
      sample_weights: Optional JAX array of weights. If provided, it must be
        broadcastable to the shape of `labels` (which should also be compatible
        with `predictions`' shape).

    Returns:
      An updated instance of `Accuracy` metric.

    Raises:
      ValueError: If JAX operations (like broadcasting or arithmetic) fail due
        to incompatible shapes or types among `predictions`, `labels`, and
        `sample_weights`. For instance, if `predictions` and `labels` shapes
        are not identical and not broadcastable to a common shape for
        comparison, or if `sample_weights` cannot be broadcast to `labels`'
        shape.
    """
    predictions, labels, sample_weights = base.align_elementwise_inputs(
        predictions, labels, sample_weights
    )
    correct = predictions == labels
    count = jnp.ones_like(labels, dtype=jnp.int32)
    if sample_weights is not None:
      correct, count = _apply_sample_weights(sample_weights, correct, count)
    return cls(
        total=correct.sum(),
        count=count.sum(),
    )


@flax.struct.dataclass
class Precision(clu_metrics.Metric):
  r"""Computes precision for binary classification.

  It is calculated as:

  .. math::
      Precision = \frac{TP}{TP + FP}

  where:
      - TP (True Positives): Number of correctly predicted positive cases
      - FP (False Positives): Number of incorrectly predicted positive cases

  A threshold parameter (default 0.5) is used to convert probability predictions
  to binary predictions.

  Attributes:
    true_positives: The count of true positive instances from the given data,
      label, and threshold.
    false_positives: The count of false positive instances from the given data,
      label, and threshold.
  """

  true_positives: jax.Array
  false_positives: jax.Array

  @classmethod
  def empty(cls) -> 'Precision':
    return cls(
        true_positives=jnp.array(0, jnp.float32),
        false_positives=jnp.array(0, jnp.float32),
    )

  @classmethod
  def from_model_output(
      cls,
      predictions: jax.Array,
      labels: jax.Array,
      threshold: float = 0.5,
  ) -> 'Precision':
    """Updates the metric.

    Args:
      predictions: A floating point 1D vector whose values are in the range [0,
        1]. The shape should be (batch_size,).
      labels: True value. The value is expected to be 0 or 1. The shape should
        be (batch_size,).
      threshold: The threshold to use for the binary classification.

    Returns:
      Updated Precision metric. The shape should be a single scalar.

    Raises:
      ValueError: If type of `labels` is wrong or the shapes of `predictions`
      and `labels` are incompatible.
    """
    pred_is_pos = predictions >= threshold
    true_positives = jnp.sum(pred_is_pos & (labels == 1))
    false_positives = jnp.sum(pred_is_pos & (labels == 0))

    return cls(true_positives=true_positives, false_positives=false_positives)

  def merge(self, other: 'Precision') -> 'Precision':
    return type(self)(
        true_positives=self.true_positives + other.true_positives,
        false_positives=self.false_positives + other.false_positives,
    )

  def compute(self) -> jax.Array:
    return base.divide_no_nan(
        self.true_positives, (self.true_positives + self.false_positives)
    )


@flax.struct.dataclass
class Recall(clu_metrics.Metric):
  r"""Computes recall for binary classification.

  It is calculated as:

  .. math::
      Recall = \frac{TP}{TP + FN}

  where:
      - TP (True Positives): Number of correctly predicted positive cases
      - FN (False Negatives): Number of incorrectly predicted negative cases

  A threshold parameter (default 0.5) is used to convert probability predictions
  to binary predictions.

  Attributes:
    true_positives: The count of true positive instances from the given data,
      label, and threshold.
    false_negatives: The count of false negative instances from the given data,
      label, and threshold.
  """

  true_positives: jax.Array
  false_negatives: jax.Array

  @classmethod
  def empty(cls) -> 'Recall':
    return cls(
        true_positives=jnp.array(0, jnp.float32),
        false_negatives=jnp.array(0, jnp.float32),
    )

  @classmethod
  def from_model_output(
      cls, predictions: jax.Array, labels: jax.Array, threshold: float = 0.5
  ) -> 'Recall':
    """Updates the metric.

    Args:
      predictions: A floating point 1D vector whose values are in the range [0,
        1]. The shape should be (batch_size,).
      labels: True value. The value is expected to be 0 or 1. The shape should
        be (batch_size,).
      threshold: The threshold to use for the binary classification.

    Returns:
      Updated Recall metric. The shape should be a single scalar.

    Raises:
      ValueError: If type of `labels` is wrong or the shapes of `predictions`
      and `labels` are incompatible.
    """
    pred_is_pos = predictions >= threshold
    true_positives = jnp.sum(pred_is_pos & (labels == 1))
    false_negatives = jnp.sum(~pred_is_pos & (labels == 1))

    return cls(true_positives=true_positives, false_negatives=false_negatives)

  def merge(self, other: 'Recall') -> 'Recall':
    return type(self)(
        true_positives=self.true_positives + other.true_positives,
        false_negatives=self.false_negatives + other.false_negatives,
    )

  def compute(self) -> jax.Array:
    return base.divide_no_nan(
        self.true_positives, (self.true_positives + self.false_negatives)
    )


@flax.struct.dataclass
class AUCPR(clu_metrics.Metric):
  r"""Computes area under the precision-recall curve for binary classification.

  The Precision-Recall curve shows the tradeoff between precision and recall at
  different
  classification thresholds. The area under this curve (AUC-PR) provides a
  single score
  that represents the model's ability to identify positive cases across
  all possible classification thresholds, particularly in imbalanced datasets.

  For each threshold :math:`t`, precision and recall are calculated as:

  .. math::
    Precision(t) = \frac{TP(t)}{TP(t) + FP(t)}

    Recall(t) = \frac{TP(t)}{TP(t) + FN(t)}

  The AUC-PR is then computed using interpolation:

  .. math::
    AUC-PR = \sum_{i=1}^{n-1} (R_{i+1} - R_i) \cdot \frac{P_i + P_{i+1}}{2}

  where:
    - :math:`P_i` is precision at threshold i
    - :math:`R_i` is recall at threshold i
    - :math:`n` is the number of thresholds

  AUC-PR Curve metric have a number of known issues so use it with caution.
  - PR curves are highly class balance sensitive.
  - PR is a non-monotonic function and thus its "area" is not directly
    proportional to performance.
  - PR-AUC has no standard implementation and different libraries will give
    different results. Some libraries will interpolate between points, others
    will assume a step function (or trapezoidal as sklearn does). Some libraries
    will compute the convex hull of the PR curve, others will not. Because PR is
    non monotonic, its value is sensitive to the number of samples along the
    curve (more so than ROC-AUC).

  Attributes:
    true_positives: The count of true positive instances from the given data and
      label at each threshold.
    false_positives: The count of false positive instances from the given data
      and label at each threshold.
    false_negatives: The count of false negative instances from the given data
      and label at each threshold.
  """

  # shape: (threshold, 1)
  true_positives: jax.Array
  false_positives: jax.Array
  false_negatives: jax.Array
  num_thresholds: int

  @classmethod
  def empty(cls) -> 'AUCPR':
    """Returns an empty AUCPR metric with 200 zeroed threshold counts."""
    return cls.empty_with_thresholds(num_thresholds=200)

  @classmethod
  def empty_with_thresholds(cls, num_thresholds: int = 200) -> 'AUCPR':
    """Returns an empty AUCPR metric with zeroed threshold counts.

    Args:
      num_thresholds: The number of thresholds to use. Must be at least 2.
        Default is 200.

    Returns:
      An empty `AUCPR` instance with zeroed arrays of shape `(num_thresholds,)`.

    Raises:
      ValueError: If `num_thresholds` is less than 2.
    """
    _validate_num_thresholds(num_thresholds)
    return cls(
        true_positives=jnp.zeros((num_thresholds,), jnp.float32),
        false_positives=jnp.zeros((num_thresholds,), jnp.float32),
        false_negatives=jnp.zeros((num_thresholds,), jnp.float32),
        num_thresholds=num_thresholds,
    )

  @classmethod
  def from_model_output(
      cls,
      predictions: jax.Array,
      labels: jax.Array,
      sample_weights: jax.Array | None = None,
      num_thresholds: int = 200,
  ) -> 'AUCPR':
    """Updates the metric.

    Args:
      predictions: A floating point 1D vector whose values are in the range [0,
        1]. The shape should be (batch_size,).
      labels: True value. The value is expected to be 0 or 1. The shape should
        be (batch_size,).
      sample_weights: An optional floating point 1D vector representing the
        weight of each sample. The shape should be (batch_size,).
      num_thresholds: The number of thresholds to use. Default is 200.

    Returns:
      The area under the precision-recall curve. The shape should be a single
      scalar.

    Raises:
      ValueError: If type of `labels` is wrong or the shapes of `predictions`
      and `labels` are incompatible.
    """
    pred_is_pos = jnp.greater(
        predictions,
        _default_threshold(num_thresholds=num_thresholds)[..., None],
    )
    pred_is_neg = jnp.logical_not(pred_is_pos)
    label_is_pos = jnp.equal(labels, 1)
    label_is_neg = jnp.equal(labels, 0)

    true_positives = pred_is_pos * label_is_pos
    false_positives = pred_is_pos * label_is_neg
    false_negatives = pred_is_neg * label_is_pos

    if sample_weights is not None:
      true_positives = true_positives * sample_weights
      false_positives = false_positives * sample_weights
      false_negatives = false_negatives * sample_weights

    return cls(
        true_positives=true_positives.sum(axis=-1),
        false_positives=false_positives.sum(axis=-1),
        false_negatives=false_negatives.sum(axis=-1),
        num_thresholds=num_thresholds,
    )

  def merge(self, other: 'AUCPR') -> 'AUCPR':
    if self.true_positives.shape != other.true_positives.shape:
      raise ValueError(
          'Cannot merge AUCPR metrics with different threshold shapes:'
          f' {self.true_positives.shape} vs {other.true_positives.shape}.'
          ' Ensure both metrics use the same `num_thresholds` (e.g., use'
          ' `AUCPR.empty_with_thresholds(num_thresholds=...)`).'
      )
    return type(self)(
        true_positives=self.true_positives + other.true_positives,
        false_positives=self.false_positives + other.false_positives,
        false_negatives=self.false_negatives + other.false_negatives,
        num_thresholds=self.num_thresholds,
    )

  def interpolate_pr_auc(self) -> jax.Array:
    """Interpolation formula inspired by section 4 of Davis & Goadrich 2006.

    https://minds.wisconsin.edu/handle/1793/60482

    Note here we derive & use a closed formula not present in the paper
    as follows:

      Precision = TP / (TP + FP) = TP / P

    Modeling all of TP (true positive), FP (false positive) and their sum
    P = TP + FP (predicted positive) as varying linearly within each
    interval [A, B] between successive thresholds, we get

      Precision slope = dTP / dP
                      = (TP_B - TP_A) / (P_B - P_A)
                      = (TP - TP_A) / (P - P_A)
      Precision = (TP_A + slope * (P - P_A)) / P

    The area within the interval is (slope / total_pos_weight) times

      int_A^B{Precision.dP} = int_A^B{(TP_A + slope * (P - P_A)) * dP / P}
      int_A^B{Precision.dP} = int_A^B{slope * dP + intercept * dP / P}

    where intercept = TP_A - slope * P_A = TP_B - slope * P_B, resulting in

      int_A^B{Precision.dP} = TP_B - TP_A + intercept * log(P_B / P_A)

    Bringing back the factor (slope / total_pos_weight) we'd put aside, we
    get

      slope * [dTP + intercept *  log(P_B / P_A)] / total_pos_weight

    where dTP == TP_B - TP_A.

    Note that when P_A == 0 the above calculation simplifies into

      int_A^B{Precision.dTP} = int_A^B{slope * dTP} = slope * (TP_B - TP_A)

    which is really equivalent to imputing constant precision throughout the
    first bucket having >0 true positives.

    Returns:
      pr_auc: A float scalar jax.Array that is an approximation of the area
      under the P-R curve.
    """
    dtp = self.true_positives[:-1] - self.true_positives[1:]
    p = self.true_positives + self.false_positives
    dp = p[:-1] - p[1:]
    prec_slope = base.divide_no_nan(dtp, jnp.maximum(dp, 0))
    intercept = self.true_positives[1:] - prec_slope * p[1:]

    # recall_relative_ratio
    safe_p_ratio = jnp.where(
        jnp.multiply(p[:-1] > 0, p[1:] > 0),
        base.divide_no_nan(
            p[:-1],
            jnp.maximum(p[1:], 0),
        ),
        jnp.ones_like(p[1:]),
    )
    # pr_auc_increment
    pr_auc_increment = base.divide_no_nan(
        prec_slope * (dtp + intercept * jnp.log(safe_p_ratio)),
        jnp.maximum(self.true_positives[1:] + self.false_negatives[1:], 0),
    )
    return jnp.sum(pr_auc_increment)

  def compute(self) -> jax.Array:
    # Use interpolation to compute the area under the PR curve to match Keras.
    return self.interpolate_pr_auc()


@flax.struct.dataclass
class AUCROC(clu_metrics.Metric):
  r"""Computes Area Under the ROC curve (AUC-ROC).

  Computes area under the receiver operation characteristic curve for binary
  classification given `predictions` and `labels`.

  The ROC curve shows the tradeoff between the true positive rate (TPR) and
  false positive
  rate (FPR) at different classification thresholds. The area under this curve
  (AUC-ROC)
  provides a single score that represents the model's ability to discriminate
  between
  positive and negative cases across all possible classification thresholds,
  regardless of class imbalance.

  For each threshold :math:`t`, TPR and FPR are calculated as:

  .. math::
      TPR(t) = \frac{TP(t)}{TP(t) + FN(t)}

      FPR(t) = \frac{FP(t)}{FP(t) + TN(t)}

  The AUC-ROC is then computed using the trapezoidal rule:

  .. math::
      AUC-ROC = \int_{0}^{1} TPR(FPR^{-1}(x)) dx

  A score of 1 represents perfect classification, while 0.5 represents random
  guessing.

  Attributes:
    true_positives: The count of true positive instances from the given data and
      label at each threshold.
    false_positives: The count of false positive instances from the given data
      and label at each threshold.
    total_count: The count of every data point.
  """

  # shape: (threshold, 1)
  true_positives: jax.Array
  true_negatives: jax.Array
  false_positives: jax.Array
  false_negatives: jax.Array
  num_thresholds: int

  @classmethod
  def empty(cls) -> 'AUCROC':
    """Returns an empty AUCROC metric with 200 zeroed threshold counts."""
    return cls.empty_with_thresholds(num_thresholds=200)

  @classmethod
  def empty_with_thresholds(cls, num_thresholds: int = 200) -> 'AUCROC':
    """Returns an empty AUCROC metric with zeroed threshold counts.

    Args:
      num_thresholds: The number of thresholds to use. Must be at least 2.
        Default is 200.

    Returns:
      An empty `AUCROC` instance with zeroed arrays of shape
      `(num_thresholds,)`.

    Raises:
      ValueError: If `num_thresholds` is less than 2.
    """
    _validate_num_thresholds(num_thresholds)
    return cls(
        true_positives=jnp.zeros((num_thresholds,), jnp.float32),
        true_negatives=jnp.zeros((num_thresholds,), jnp.float32),
        false_positives=jnp.zeros((num_thresholds,), jnp.float32),
        false_negatives=jnp.zeros((num_thresholds,), jnp.float32),
        num_thresholds=num_thresholds,
    )

  @classmethod
  def from_model_output(
      cls,
      predictions: jax.Array,
      labels: jax.Array,
      sample_weights: jax.Array | None = None,
      num_thresholds: int = 200,
  ) -> 'AUCROC':
    """Updates the metric.

    Args:
      predictions: A floating point 1D vector whose values are in the range [0,
        1]. The shape should be (batch_size,).
      labels: True value. The value is expected to be 0 or 1. The shape should
        be (batch_size,).
      sample_weights: An optional floating point 1D vector representing the
        weight of each sample. The shape should be (batch_size,).
      num_thresholds: The number of thresholds to use. Default is 200.

    Returns:
      The area under the receiver operation characteristic curve. The shape
      should be a single scalar.

    Raises:
      ValueError: If type of `labels` is wrong or the shapes of `predictions`
      and `labels` are incompatible.
    """
    pred_is_pos = jnp.greater(
        predictions,
        _default_threshold(num_thresholds=num_thresholds)[..., None],
    )
    pred_is_neg = jnp.logical_not(pred_is_pos)
    label_is_pos = jnp.equal(labels, 1)
    label_is_neg = jnp.equal(labels, 0)

    true_positives = pred_is_pos * label_is_pos
    true_negatives = pred_is_neg * label_is_neg
    false_positives = pred_is_pos * label_is_neg
    false_negatives = pred_is_neg * label_is_pos

    if sample_weights is not None:
      true_positives = true_positives * sample_weights
      true_negatives = true_negatives * sample_weights
      false_positives = false_positives * sample_weights
      false_negatives = false_negatives * sample_weights

    return cls(
        true_positives=true_positives.sum(axis=-1),
        true_negatives=true_negatives.sum(axis=-1),
        false_positives=false_positives.sum(axis=-1),
        false_negatives=false_negatives.sum(axis=-1),
        num_thresholds=num_thresholds,
    )

  def merge(self, other: 'AUCROC') -> 'AUCROC':
    if self.true_positives.shape != other.true_positives.shape:
      raise ValueError(
          'Cannot merge AUCROC metrics with different threshold shapes:'
          f' {self.true_positives.shape} vs {other.true_positives.shape}.'
          ' Ensure both metrics use the same `num_thresholds` (e.g., use'
          ' `AUCROC.empty_with_thresholds(num_thresholds=...)`).'
      )
    return type(self)(
        true_positives=self.true_positives + other.true_positives,
        true_negatives=self.true_negatives + other.true_negatives,
        false_positives=self.false_positives + other.false_positives,
        false_negatives=self.false_negatives + other.false_negatives,
        num_thresholds=self.num_thresholds,
    )

  def compute(self) -> jax.Array:
    tp_rate = base.divide_no_nan(
        self.true_positives, self.true_positives + self.false_negatives
    )
    fp_rate = base.divide_no_nan(
        self.false_positives, self.false_positives + self.true_negatives
    )
    # Threshold goes from 0 to 1, so trapezoid is negative.
    auc = jnp.trapezoid(tp_rate, fp_rate) * -1
    return jnp.where(auc == 0, jnp.zeros_like(auc), auc)


@flax.struct.dataclass
class FBetaScore(clu_metrics.Metric):
  """F-Beta score Metric class.

  Computes the F-Beta score for the binary classification given 'predictions'
  and 'labels'.

  Formula for F-Beta Score:
      b2 = beta ** 2
      f_beta_score = ((1 + b2) * (precision * recall)) / (precision * b2 +
      recall)

  F-Beta turns into the F1 Score when beta = 1.0

  Attributes:
    true_positives: The count of true positive instances from the given data,
      label, and threshold.
    false_positives: The count of false positive instances from the given data,
      label, and threshold.
    false_negatives: The count of false negative instances from the given data,
      label, and threshold.
    beta: The beta value used in the F-Score metric.
  """

  true_positives: jax.Array
  false_positives: jax.Array
  false_negatives: jax.Array
  beta: float = 1.0

  # Reset the variables for the class
  @classmethod
  def empty(cls) -> 'FBetaScore':
    return cls(
        true_positives=jnp.array(0, jnp.float32),
        false_positives=jnp.array(0, jnp.float32),
        false_negatives=jnp.array(0, jnp.float32),
        beta=1.0,
    )

  @classmethod
  def from_model_output(
      cls,
      predictions: jax.Array,
      labels: jax.Array,
      beta: float = 1.0,
      threshold: float = 0.5,
  ) -> 'FBetaScore':
    """Updates the metric.

    Note: When only predictions and labels are given, the score calculated is
    the F1 score if the FBetaScore beta value has not been previously modified.

    Args:
        predictions: A floating point 1D vector whose values are in the range
          [0, 1]. The shape should be (batch_size,).
        labels: True value. The value is expected to be 0 or 1. The shape should
          be (batch_size,).
        beta: beta value to use in the F-Score metric. A floating number.
        threshold: threshold value to use in the F-Score metric. A floating
          number.

    Returns:
        The updated FBetaScore object.

    Raises:
        ValueError: If type of `labels` is wrong or the shapes of `predictions`
        and `labels` are incompatible. If the beta or threshold are invalid
        values
        an error is raised as well.
    """

    # Ensure that beta is a floating number and a valid number
    if not isinstance(beta, float):
      raise ValueError('The "Beta" value must be a floating number.')
    if beta <= 0.0:
      raise ValueError('The "Beta" value must be larger than 0.0.')

    # Ensure that threshold is a floating number and a valid number
    if not isinstance(threshold, float):
      raise ValueError('The "Threshold" value must be a floating number.')
    if threshold < 0.0 or threshold > 1.0:
      raise ValueError('The "Threshold" value must be between 0 and 1.')

    # Modify predictions with the given threshold value
    pred_is_pos = predictions >= threshold
    label_is_pos = labels == 1

    # Assign the true_positive, false_positive, and false_negative their values
    true_positives = jnp.sum(pred_is_pos & label_is_pos, axis=0)
    false_positives = jnp.sum(pred_is_pos & ~label_is_pos, axis=0)
    false_negatives = jnp.sum(~pred_is_pos & label_is_pos, axis=0)

    return cls(
        true_positives=true_positives,
        false_positives=false_positives,
        false_negatives=false_negatives,
        beta=beta,
    )

  # Compute the F-Beta score metric
  def compute(self) -> jax.Array:

    # Compute the numerator and denominator of the F-Score formula
    precision = base.divide_no_nan(
        self.true_positives,
        self.true_positives + self.false_positives,
    )
    recall = base.divide_no_nan(
        self.true_positives,
        self.true_positives + self.false_negatives,
    )

    b2 = self.beta**2
    numerator = (1 + b2) * (precision * recall)
    denominator = (b2 * precision) + recall

    return base.divide_no_nan(numerator, denominator)


@flax.struct.dataclass
class BinaryAccuracy(base.Average):
  r"""Computes binary classification accuracy for predictions and labels.

  This metric calculates the proportion of correct predictions by comparing
  `predictions >= threshold` and `labels` element-wise. It is the ratio of the
  sum of weighted correct predictions to the sum of all corresponding weights.
  If no `sample_weights` are provided, weights default to 1 for each element.
  """

  @classmethod
  def from_model_output(  # pyrefly: ignore[bad-override]
      cls,
      predictions: jax.Array,
      labels: jax.Array,
      sample_weights: jax.Array | None = None,
      threshold: float = 0.5,
  ) -> 'BinaryAccuracy':
    """Updates the metric state with new `predictions` and `labels`.

    Args:
      predictions: JAX array of predicted values. Expected to have a shape
        compatible with `labels` for element-wise comparison (e.g.,
        `(batch_size,)`, `(batch_size, 1)`).
      labels: JAX array of true values. Expected to have a shape compatible with
        `predictions` for element-wise comparison.
      sample_weights: Optional JAX array of weights. If provided, it must be
        broadcastable to the shape of `labels` (which should also be compatible
        with `predictions`' shape).
      threshold: The threshold parameter used to convert predicted probabilities
        to binary decisions.

    Returns:
      An updated instance of `BinaryAccuracy` metric.
    """
    predictions, labels = _squeeze_mismatching_trailing_ones(
        predictions, labels
    )
    correct = (predictions >= threshold) == labels
    count = jnp.ones_like(labels, dtype=jnp.int32)
    if sample_weights is not None:
      correct, count = _apply_sample_weights(sample_weights, correct, count)
    return cls(
        total=correct.sum(),
        count=count.sum(),
    )


@flax.struct.dataclass
class CategoricalAccuracy(base.Average):
  r"""Computes accuracy for one-hot categorical classification models.

  This metric calculates the frequency with which the predicted class matches
  the true class by comparing `argmax(predictions, axis=-1)` and
  `argmax(labels, axis=-1)`. If no `sample_weights` are provided, weights
  default to 1 for each element.
  """

  @classmethod
  def from_model_output(  # pyrefly: ignore[bad-override]
      cls,
      predictions: jax.Array,
      labels: jax.Array,
      sample_weights: jax.Array | None = None,
  ) -> 'CategoricalAccuracy':
    """Updates the metric state with new `predictions` and `labels`.

    Args:
      predictions: JAX array of predicted values (typically logits or
        probabilities). Expected to have a shape compatible with `labels` (e.g.,
        `(batch_size, num_classes)`, `(batch_size, seq_len, num_features)`).
      labels: JAX array of true one-hot values. Expected to have the same shape
        as `predictions`.
      sample_weights: Optional JAX array of weights. If provided, it must be
        broadcastable to the shape of `labels` (which should also be compatible
        with `predictions`' shape).

    Returns:
      An updated instance of `CategoricalAccuracy` metric.
    """
    correct = jnp.argmax(predictions, axis=-1) == jnp.argmax(labels, axis=-1)
    count = jnp.ones_like(correct, dtype=jnp.int32)
    if sample_weights is not None:
      correct, count = _apply_sample_weights(sample_weights, correct, count)
    return cls(
        total=correct.sum(),
        count=count.sum(),
    )


@flax.struct.dataclass
class SparseCategoricalAccuracy(base.Average):
  r"""Computes accuracy for sparse categorical classification models.

  This metric calculates the frequency with which the predicted class matches
  the integer target class by comparing `argmax(predictions, axis=-1)` and
  `labels`. If no `sample_weights` are provided, weights default to 1 for
  each element.
  """

  @classmethod
  def from_model_output(  # pyrefly: ignore[bad-override]
      cls,
      predictions: jax.Array,
      labels: jax.Array,
      sample_weights: jax.Array | None = None,
  ) -> 'SparseCategoricalAccuracy':
    """Updates the metric state with new `predictions` and `labels`.

    Args:
      predictions: JAX array of predicted values (typically logits or
        probabilities). Expected to have one additional class dimension at the
        end compared to `labels` (e.g., predictions: `(batch_size, num_classes)`
        and labels: `(batch_size,)`).
      labels: JAX array of true integer values. Expected to have a shape
        compatible with `predictions` for element-wise comparison (e.g.,
        `(batch_size,)`, `(batch_size, 1)`, `(batch_size, seq_len)`).
      sample_weights: Optional JAX array of weights. If provided, it must be
        broadcastable to the shape of `labels` (which should also be compatible
        with `predictions`' shape).

    Returns:
      An updated instance of `SparseCategoricalAccuracy` metric.
    """
    if labels.ndim == predictions.ndim and labels.shape[-1] == 1:
      labels = jnp.squeeze(labels, axis=-1)
    correct = jnp.argmax(predictions, axis=-1) == labels
    count = jnp.ones_like(labels, dtype=jnp.int32)
    if sample_weights is not None:
      correct, count = _apply_sample_weights(sample_weights, correct, count)
    return cls(
        total=correct.sum(),
        count=count.sum(),
    )


@flax.struct.dataclass
class TopKCategoricalAccuracy(base.Average):
  r"""Computes top-k accuracy for one-hot categorical classification models.

  This metric calculates the frequency with which the true class (`argmax(
  labels, axis=-1)`) is among the top `k` predicted classes. If no
  `sample_weights` are provided, weights default to 1 for each element.
  """

  @classmethod
  def from_model_output(  # pyrefly: ignore[bad-override]
      cls,
      predictions: jax.Array,
      labels: jax.Array,
      sample_weights: jax.Array | None = None,
      k: int = 5,
  ) -> 'TopKCategoricalAccuracy':
    """Updates the metric state with new `predictions` and `labels`.

    Args:
      predictions: JAX array of predicted values (typically logits or
        probabilities) of shape `(..., num_classes)`.
      labels: JAX array of true one-hot values of shape `(..., num_classes)`.
      sample_weights: Optional JAX array of weights broadcastable to `labels`.
      k: Number of top elements to look at for computing accuracy. Defaults to
        5.

    Returns:
      An updated instance of `TopKCategoricalAccuracy` metric.
    """
    targets = jnp.argmax(labels, axis=-1, keepdims=True)
    correct = _in_top_k(targets, predictions, k)
    count = jnp.ones_like(correct, dtype=jnp.int32)
    if sample_weights is not None:
      correct, count = _apply_sample_weights(sample_weights, correct, count)
    return cls(
        total=correct.sum(),
        count=count.sum(),
    )


@flax.struct.dataclass
class SparseTopKCategoricalAccuracy(base.Average):
  r"""Computes top-k accuracy for sparse categorical classification models.

  This metric calculates the frequency with which the integer target class
  (`labels`) is among the top `k` predicted classes. If no `sample_weights`
  are provided, weights default to 1 for each element.
  """

  @classmethod
  def from_model_output(  # pyrefly: ignore[bad-override]
      cls,
      predictions: jax.Array,
      labels: jax.Array,
      sample_weights: jax.Array | None = None,
      k: int = 5,
  ) -> 'SparseTopKCategoricalAccuracy':
    """Updates the metric state with new `predictions` and `labels`.

    Args:
      predictions: JAX array of predicted values (typically logits or
        probabilities) of shape `(..., num_classes)`.
      labels: JAX array of true integer class indices of shape `(...)` or `(...,
        1)`.
      sample_weights: Optional JAX array of weights broadcastable to `labels`.
      k: Number of top elements to look at for computing accuracy. Defaults to
        5.

    Returns:
      An updated instance of `SparseTopKCategoricalAccuracy` metric.
    """
    if labels.ndim == predictions.ndim - 1:
      labels = jnp.expand_dims(labels, axis=-1)
    correct = _in_top_k(labels, predictions, k)
    count = jnp.ones_like(correct, dtype=jnp.int32)
    if sample_weights is not None:
      correct, count = _apply_sample_weights(sample_weights, correct, count)
    return cls(
        total=correct.sum(),
        count=count.sum(),
    )


@flax.struct.dataclass
class _CalibrationError(clu_metrics.Metric):
  """Base class for Top-label Calibration Error metrics.

  Attributes:
    acc_sum: Sum of accuracies in each bin of shape `(n_bins,)`.
    conf_sum: Sum of confidences in each bin of shape `(n_bins,)`.
    count_bin: Count of samples in each bin of shape `(n_bins,)`.
    n_bins: Number of uniform bins. Defaults to 15.
    norm: Norm type ('l1', 'l2', or 'max'). Defaults to 'l1'.
  """

  acc_sum: jax.Array
  conf_sum: jax.Array
  count_bin: jax.Array
  n_bins: int = flax.struct.field(pytree_node=False, default=15)
  norm: str = flax.struct.field(pytree_node=False, default='l1')

  @classmethod
  def empty(cls) -> '_CalibrationError':
    return cls(
        acc_sum=jnp.array(0, jnp.float32),
        conf_sum=jnp.array(0, jnp.float32),
        count_bin=jnp.array(0, jnp.float32),
        n_bins=15,
        norm='l1',
    )

  @classmethod
  def _from_confidences(
      cls,
      confidences: jax.Array,
      accuracies: jax.Array,
      sample_weights: jax.Array | None = None,
      n_bins: int = 15,
      norm: str = 'l1',
  ) -> '_CalibrationError':
    """Accumulates accuracy, confidence, and count per uniform bin in [0, 1]."""
    if not isinstance(n_bins, int) or n_bins < 1:
      raise ValueError(
          f'Expected argument `n_bins` to be an integer >= 1, but got {n_bins}.'
      )
    if norm not in ('l1', 'l2', 'max'):
      raise ValueError(
          "Expected argument `norm` to be one of ('l1', 'l2', 'max'),"
          f' but got {norm!r}.'
      )

    if sample_weights is not None:
      confidences, sample_weights = _squeeze_mismatching_trailing_ones(
          confidences, sample_weights
      )
      accuracies, sample_weights = _squeeze_mismatching_trailing_ones(
          accuracies, sample_weights
      )

    bin_boundaries = jnp.linspace(0.0, 1.0, n_bins + 1, dtype=jnp.float32)
    indices = jnp.searchsorted(bin_boundaries, confidences, side='right') - 1
    indices = jnp.clip(indices, 0, n_bins)

    weights = jnp.ones_like(confidences, dtype=jnp.float32)
    if sample_weights is not None:
      accuracies = accuracies * sample_weights
      confidences = confidences * sample_weights
      weights = weights * sample_weights

    zeros = jnp.zeros(n_bins + 1, dtype=jnp.float32)
    return cls(
        acc_sum=zeros.at[indices].add(accuracies),
        conf_sum=zeros.at[indices].add(confidences),
        count_bin=zeros.at[indices].add(weights),
        n_bins=n_bins,
        norm=norm,
    )

  def merge(self, other: '_CalibrationError') -> '_CalibrationError':
    return type(self)(
        acc_sum=self.acc_sum + other.acc_sum,
        conf_sum=self.conf_sum + other.conf_sum,
        count_bin=self.count_bin + other.count_bin,
        n_bins=other.n_bins,
        norm=other.norm,
    )

  def compute(self) -> jax.Array:
    acc_bin = base.divide_no_nan(self.acc_sum, self.count_bin)
    conf_bin = base.divide_no_nan(self.conf_sum, self.count_bin)
    prop_bin = base.divide_no_nan(self.count_bin, jnp.sum(self.count_bin))
    abs_diff = jnp.abs(acc_bin - conf_bin)
    if self.norm == 'l1':
      return jnp.sum(abs_diff * prop_bin)
    if self.norm == 'l2':
      return jnp.sqrt(jnp.sum(jnp.square(abs_diff) * prop_bin))
    if self.norm == 'max':
      return jnp.max(abs_diff)
    raise ValueError(
        "Expected argument `norm` to be one of ('l1', 'l2', 'max'),"
        f' but got {self.norm!r}.'
    )


@flax.struct.dataclass
class BinaryCalibrationError(_CalibrationError):
  r"""Computes Top-label Calibration Error for binary classification tasks.

  Follows the TorchMetrics `BinaryCalibrationError` standard. Given predicted
  probabilities or logits `predictions` and binary targets `labels` in `{0, 1}`,
  bins predictions into `n_bins` uniform intervals over `[0, 1]` and computes:

  .. math::
      \text{ECE (l1)} = \sum_{i=1}^{N} b_i |p_i - c_i|

  .. math::
      \text{RMSCE (l2)} = \sqrt{\sum_{i=1}^{N} b_i (p_i - c_i)^2}

  .. math::
      \text{MCE (max)} = \max_{i} |p_i - c_i|

  where :math:`p_i` is the empirical accuracy in bin :math:`i`, :math:`c_i` is
  the mean predicted confidence in bin :math:`i`, and :math:`b_i` is the
  fraction of samples falling into bin :math:`i`.
  """

  @classmethod
  def from_model_output(
      cls,
      predictions: jax.Array,
      labels: jax.Array,
      sample_weights: jax.Array | None = None,
      n_bins: int = 15,
      norm: str = 'l1',
  ) -> 'BinaryCalibrationError':
    """Updates `BinaryCalibrationError` from predictions and binary labels.

    Args:
      predictions: Floating-point JAX array of probabilities in `[0, 1]` or
        logits outside `[0, 1]` (auto-normalized via sigmoid) of shape `(N,
        ...)`.
      labels: Binary ground-truth labels in `{0, 1}` of shape compatible with
        `predictions`.
      sample_weights: Optional sample weights broadcastable to `predictions`.
      n_bins: Number of uniform bins in `[0, 1]`. Defaults to 15.
      norm: Norm used to aggregate bin calibration errors (`'l1'`, `'l2'`, or
        `'max'`). Defaults to `'l1'`.

    Returns:
      An updated `BinaryCalibrationError` instance.
    """
    predictions, labels = _squeeze_mismatching_trailing_ones(
        predictions, labels
    )
    predictions = predictions.astype(jnp.float32)
    is_logits = jnp.any((predictions < 0.0) | (predictions > 1.0))
    confidences = jnp.where(is_logits, jax.nn.sigmoid(predictions), predictions)
    accuracies = labels == 1
    return cls._from_confidences(  # pyrefly: ignore[bad-return]
        confidences, accuracies, sample_weights, n_bins, norm
    )


@flax.struct.dataclass
class MulticlassCalibrationError(_CalibrationError):
  r"""Computes Top-label Calibration Error for multiclass classification tasks.

  Follows the TorchMetrics `MulticlassCalibrationError` standard. Given
  predicted class probabilities or logits `predictions` of shape `(...,
  num_classes)` and ground-truth `labels`, extracts the top-1 confidence
  `max(probs, axis=-1)` and top-1 accuracy `argmax(probs, axis=-1) == targets`,
  bins them into `n_bins` uniform intervals over `[0, 1]`, and computes the
  `'l1'` (ECE), `'l2'` (RMSCE), or `'max'` (MCE) calibration error.
  """

  @classmethod
  def from_model_output(
      cls,
      predictions: jax.Array,
      labels: jax.Array,
      sample_weights: jax.Array | None = None,
      n_bins: int = 15,
      norm: str = 'l1',
  ) -> 'MulticlassCalibrationError':
    """Updates `MulticlassCalibrationError` from predictions and labels.

    Args:
      predictions: Floating-point JAX array of class probabilities in `[0, 1]`
        or logits outside `[0, 1]` (auto-normalized via softmax) of shape `(...,
        num_classes)`.
      labels: Ground-truth integer class indices of shape `(...)` or `(..., 1)`,
        or one-hot encoded labels of shape `(..., num_classes)`.
      sample_weights: Optional sample weights broadcastable to `labels`.
      n_bins: Number of uniform bins in `[0, 1]`. Defaults to 15.
      norm: Norm used to aggregate bin calibration errors (`'l1'`, `'l2'`, or
        `'max'`). Defaults to `'l1'`.

    Returns:
      An updated `MulticlassCalibrationError` instance.
    """
    if labels.ndim == predictions.ndim and labels.shape[-1] > 1:
      labels = jnp.argmax(labels, axis=-1)

    predictions = predictions.astype(jnp.float32)
    is_logits = jnp.any((predictions < 0.0) | (predictions > 1.0))
    probs = jnp.where(
        is_logits, jax.nn.softmax(predictions, axis=-1), predictions
    )

    confidences = jnp.max(probs, axis=-1)
    pred_classes, targets = _squeeze_mismatching_trailing_ones(
        jnp.argmax(probs, axis=-1), labels
    )
    accuracies = pred_classes == targets
    return cls._from_confidences(  # pyrefly: ignore[bad-return]
        confidences, accuracies, sample_weights, n_bins, norm
    )
