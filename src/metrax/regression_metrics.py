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

"""A collection of different metrics for regression models."""

from clu import metrics as clu_metrics
import flax
import jax
import jax.numpy as jnp
from metrax import base


@flax.struct.dataclass
class MAE(base.Average):
  r"""Computes mean absolute error for regression problems.

  The mean absolute error without sample weights is defined as:

  .. math::
      MAE = \frac{1}{N} \sum_{i=1}^{N} |y_i - \hat{y}_i|

  When sample weights :math:`w_i` are provided, the weighted mean absolute error
  is:

  .. math::
      MAE = \frac{\sum_{i=1}^{N} w_i|y_i - \hat{y}_i|}{\sum_{i=1}^{N} w_i}

  where:
      - :math:`y_i` are true values
      - :math:`\hat{y}_i` are predictions
      - :math:`w_i` are sample weights
      - :math:`N` is the number of samples
  """

  @classmethod
  def from_model_output(  # pyrefly: ignore[bad-override]
      cls,
      predictions: jax.Array,
      labels: jax.Array,
      sample_weights: jax.Array | None = None,
  ) -> 'MAE':
    """Updates the metric.

    Args:
      predictions: A floating point 1D vector representing the prediction
        generated from the model. The shape should be (batch_size,).
      labels: True value. The shape should be (batch_size,).
      sample_weights: An optional floating point 1D vector representing the
        weight of each sample. The shape should be (batch_size,).

    Returns:
      Updated MAE metric. The shape should be a single scalar.

    Raises:
      ValueError: If type of `labels` is wrong or the shapes of `predictions`
      and `labels` are incompatible.
    """
    return super().from_model_output(  # pyrefly: ignore[bad-return]
        values=jnp.abs(predictions - labels),
        sample_weights=sample_weights,
    )


@flax.struct.dataclass
class MSE(base.Average):
  r"""Computes mean squared error for regression problems.

  The mean squared error without sample weights is defined as:

  .. math::
      MSE = \frac{1}{N} \sum_{i=1}^{N} (y_i - \hat{y}_i)^2

  When sample weights :math:`w_i` are provided, the weighted mean squared error
  is:

  .. math::
      MSE = \frac{\sum_{i=1}^{N} w_i(y_i - \hat{y}_i)^2}{\sum_{i=1}^{N} w_i}

  where:
      - :math:`y_i` are true values
      - :math:`\hat{y}_i` are predictions
      - :math:`w_i` are sample weights
      - :math:`N` is the number of samples
  """

  @classmethod
  def from_model_output(  # pyrefly: ignore[bad-override]
      cls,
      predictions: jax.Array,
      labels: jax.Array,
      sample_weights: jax.Array | None = None,
  ) -> 'MSE':
    """Updates the metric.

    Args:
      predictions: A floating point 1D vector representing the prediction
        generated from the model. The shape should be (batch_size,).
      labels: True value. The shape should be (batch_size,).
      sample_weights: An optional floating point 1D vector representing the
        weight of each sample. The shape should be (batch_size,).

    Returns:
      Updated MSE metric. The shape should be a single scalar.

    Raises:
      ValueError: If type of `labels` is wrong or the shapes of `predictions`
      and `labels` are incompatible.
    """
    return super().from_model_output(  # pyrefly: ignore[bad-return]
        values=jnp.square(predictions - labels),
        sample_weights=sample_weights,
    )


@flax.struct.dataclass
class RMSE(MSE):
  r"""Computes root mean squared error for regression problems.

  The root mean squared error without sample weights is defined as:

  .. math::
      RMSE = \sqrt{\frac{1}{N} \sum_{i=1}^{N} (y_i - \hat{y}_i)^2}

  When sample weights :math:`w_i` are provided, the weighted root mean squared
  error is:

  .. math::
      RMSE = \sqrt{\frac{\sum_{i=1}^{N} w_i(y_i - \hat{y}_i)^2}{\sum_{i=1}^{N}
      w_i}}

  where:
      - :math:`y_i` are true values
      - :math:`\hat{y}_i` are predictions
      - :math:`w_i` are sample weights
      - :math:`N` is the number of samples
  """

  def compute(self) -> jax.Array:
    return jnp.sqrt(super().compute())


@flax.struct.dataclass
class MSLE(base.Average):
  r"""Computes mean squared logarithmic error for regression problems.

  The mean squared logarithmic error is defined as:

  .. math::
      MSLE = \frac{1}{N} \sum_{i=1}^{N} (ln(y_i + 1) - ln(\hat{y}_i + 1))^2

  where:
      - :math:`y_i` are true values
      - :math:`\hat{y}_i` are predictions
      - :math:`N` is the number of samples
  """

  @classmethod
  def from_model_output(  # pyrefly: ignore[bad-override]
      cls,
      predictions: jax.Array,
      labels: jax.Array,
      sample_weights: jax.Array | None = None,
  ) -> 'MSLE':
    """Updates the metric.

    Args:
      predictions: A floating point 1D vector representing the prediction
        generated from the model. The shape should be (batch_size,).
      labels: True value. The shape should be (batch_size,).
      sample_weights: An optional floating point 1D vector representing the
        weight of each sample. The shape should be (batch_size,).

    Returns:
      Updated MSLE metric. The shape should be a single scalar.
    """
    squared_error = jnp.square(jnp.log1p(predictions) - jnp.log1p(labels))
    return super().from_model_output(  # pyrefly: ignore[bad-return]
        values=squared_error,
        sample_weights=sample_weights,
    )


@flax.struct.dataclass
class RMSLE(MSLE):
  r"""Computes root mean squared logarithmic error for regression problems.

  The root mean squared logarithmic error is defined as:

  .. math::
      RMSLE = \sqrt{\frac{1}{N} \sum_{i=1}^{N}
        (ln(y_i + 1) - ln(\hat{y}_i + 1))^2
      }

  where:
      - :math:`y_i` are true values
      - :math:`\hat{y}_i` are predictions
      - :math:`N` is the number of samples
  """

  def compute(self) -> jax.Array:
    return jnp.sqrt(super().compute())


@flax.struct.dataclass
class RSQUARED(clu_metrics.Metric):
  r"""Computes the r-squared score of a scalar or a batch of tensors.

  R-squared is a measure of how well the regression model fits the data. It
  measures the proportion of the variance in the dependent variable that is
  explained by the independent variable(s). It is defined as 1 - SSE / SST,
  where SSE is the sum of squared errors and SST is the total sum of squares.

  .. math::
      R^2 = 1 - \frac{SSE}{SST}

  where:
      .. math::
          SSE = \sum_{i=1}^{N} (y_i - \hat{y}_i)^2
      .. math::
          SST = \sum_{i=1}^{N} (y_i - \bar{y})^2

  When sample weights :math:`w_i` are provided:

  .. math::
      R^2 = 1 - \frac{\sum_{i=1}^{N} w_i(y_i - \hat{y}_i)^2}{\sum_{i=1}^{N}
      w_i(y_i - \bar{y})^2}

  where:
      - :math:`y_i` are true values
      - :math:`\hat{y}_i` are predictions
      - :math:`\bar{y}` is the mean of true values
      - :math:`w_i` are sample weights
      - :math:`N` is the number of samples

  The score ranges from -∞ to 1, where 1 indicates perfect prediction and 0
  indicates
  that the model performs no better than a horizontal line.
  """

  total: jax.Array
  count: jax.Array
  sum_of_squared_error: jax.Array
  sum_of_squared_label: jax.Array

  @classmethod
  def empty(cls) -> 'RSQUARED':
    return cls(
        total=jnp.array(0, jnp.float32),
        count=jnp.array(0, jnp.float32),
        sum_of_squared_error=jnp.array(0, jnp.float32),
        sum_of_squared_label=jnp.array(0, jnp.float32),
    )

  @classmethod
  def from_model_output(
      cls,
      predictions: jax.Array,
      labels: jax.Array,
      sample_weights: jax.Array | None = None,
  ) -> 'RSQUARED':
    """Updates the metric.

    Args:
      predictions: A floating point 1D vector representing the prediction
        generated from the model. The shape should be (batch_size,).
      labels: True value. The shape should be (batch_size,).
      sample_weights: An optional floating point 1D vector representing the
        weight of each sample. The shape should be (batch_size,).

    Returns:
      Updated RSQUARED metric. The shape should be a single scalar.

    Raises:
      ValueError: If type of `labels` is wrong or the shapes of `predictions`
      and `labels` are incompatible.
    """
    count = jnp.ones_like(labels, dtype=jnp.int32)
    squared_error = jnp.power(labels - predictions, 2)
    squared_label = jnp.power(labels, 2)
    if sample_weights is not None:
      labels = labels * sample_weights
      count = count * sample_weights
      squared_error = squared_error * sample_weights
      squared_label = squared_label * sample_weights
    return cls(
        total=labels.sum(),
        count=count.sum(),
        sum_of_squared_error=squared_error.sum(),
        sum_of_squared_label=squared_label.sum(),
    )

  def merge(self, other: 'RSQUARED') -> 'RSQUARED':
    return type(self)(
        total=self.total + other.total,
        count=self.count + other.count,
        sum_of_squared_error=self.sum_of_squared_error
        + other.sum_of_squared_error,
        sum_of_squared_label=self.sum_of_squared_label
        + other.sum_of_squared_label,
    )

  def compute(self) -> jax.Array:
    r"""Computes the r-squared score.

    Since we don't know the mean of the labels before we aggregate all of the
    data, we will manipulate the formula to be:
    sst = \sum_i (x_i - mean)^2
        = \sum_i (x_i^2 - 2 x_i mean + mean^2)
        = \sum_i x_i^2 - 2 mean \sum_i x_i + N * mean^2
        = \sum_i x_i^2 - 2 mean * N * mean + N * mean^2
        = \sum_i x_i^2 - N * mean^2

    Returns:
      The r-squared score.
    """
    mean = base.divide_no_nan(self.total, self.count)
    sst = self.sum_of_squared_label - self.count * jnp.power(mean, 2)
    return 1 - base.divide_no_nan(self.sum_of_squared_error, sst)


@flax.struct.dataclass
class SpearmanRankCorrelation(clu_metrics.Metric):
  r"""Computes the Spearman rank correlation coefficient.

  The Spearman rank correlation coefficient measures the monotonic relationship
  between two variables. It is defined as the Pearson correlation coefficient
  between the ranked variables.

  .. math::
      \rho = 1 - \frac{6 \sum d_i^2}{n(n^2 - 1)}

  where:
      - :math:`d_i` is the difference between the ranks of each observation
      - :math:`n` is the number of observations

  This implementation accumulates all `predictions` and `labels` to compute the
  exact ranks upon calling `compute()`.

  .. warning::
      For very large datasets, this may lead to Out-of-Memory (OOM) errors.

  Attributes:
    predictions: Accumulated predictions.
    labels: Accumulated labels.
  """

  predictions: jax.Array
  labels: jax.Array

  @classmethod
  def empty(cls) -> 'SpearmanRankCorrelation':
    return cls(
        predictions=jnp.array([], jnp.float32),
        labels=jnp.array([], jnp.float32),
    )

  @classmethod
  def from_model_output(
      cls,
      predictions: jax.Array,
      labels: jax.Array,
      **kwargs,
  ) -> 'SpearmanRankCorrelation':
    del kwargs
    return cls(
        predictions=predictions.flatten(),
        labels=labels.flatten(),
    )

  def merge(
      self, other: 'SpearmanRankCorrelation'
  ) -> 'SpearmanRankCorrelation':
    return type(self)(
        predictions=jnp.concatenate([self.predictions, other.predictions]),
        labels=jnp.concatenate([self.labels, other.labels]),
    )

  def compute(self) -> jax.Array:
    if self.predictions.size == 0:
      return jnp.array(jnp.nan, jnp.float32)

    rank_preds = jax.scipy.stats.rankdata(self.predictions)
    rank_labels = jax.scipy.stats.rankdata(self.labels)

    def pearson_correlation(x, y):
      mu_x = jnp.mean(x)
      mu_y = jnp.mean(y)
      xm, ym = x - mu_x, y - mu_y
      r_num = jnp.sum(xm * ym)
      r_den = jnp.sqrt(jnp.sum(xm**2) * jnp.sum(ym**2))
      return base.divide_no_nan(r_num, r_den)

    return pearson_correlation(rank_preds, rank_labels)


@flax.struct.dataclass
class MAPE(base.Average):
  r"""Computes Mean Absolute Percentage Error (MAPE) for regression problems.

  Follows the TorchMetrics `MeanAbsolutePercentageError` standard (fractional
  scale):

  .. math::
      \text{MAPE} = \frac{1}{N} \sum_{i=1}^{N}
      \frac{|y_i - \hat{y}_i|}{\max(|y_i|, \epsilon)}

  When sample weights :math:`w_i` are provided:

  .. math::
      \text{MAPE} = \frac{\sum_{i=1}^{N} w_i \frac{|y_i - \hat{y}_i|}
      {\max(|y_i|, \epsilon)}}{\sum_{i=1}^{N} w_i}

  where:
      - :math:`y_i` are true values
      - :math:`\hat{y}_i` are predictions
      - :math:`w_i` are sample weights
      - :math:`\epsilon` is a small lower bound to avoid division by zero
  """

  @classmethod
  def from_model_output(  # pyrefly: ignore[bad-override]
      cls,
      predictions: jax.Array,
      labels: jax.Array,
      sample_weights: jax.Array | None = None,
      epsilon: float = 1.17e-6,
  ) -> 'MAPE':
    """Updates the metric.

    Args:
      predictions: Floating-point array of predicted values.
      labels: Floating-point array of ground-truth values with the same shape as
        `predictions`.
      sample_weights: Optional array of sample weights broadcastable to
        `labels`.
      epsilon: Lower bound for `abs(labels)` to avoid division by zero. Defaults
        to `1.17e-6`.

    Returns:
      Updated `MAPE` metric instance.
    """
    predictions = predictions.astype(jnp.float32)
    labels = labels.astype(jnp.float32)
    abs_per_error = jnp.abs(predictions - labels) / jnp.maximum(
        jnp.abs(labels), epsilon
    )
    return super().from_model_output(  # pyrefly: ignore[bad-return]
        values=abs_per_error,
        sample_weights=sample_weights,
    )
