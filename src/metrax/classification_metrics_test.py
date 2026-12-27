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

"""Tests for metrax classification metrics."""

import os

os.environ['KERAS_BACKEND'] = 'jax'  # pylint: disable=g-import-not-at-top

from absl.testing import absltest  # pylint: disable=g-import-not-at-top
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import keras
import metrax
import numpy as np
import torch
import torchmetrics

np.random.seed(42)
BATCHES = 4
BATCH_SIZE = 8
OUTPUT_LABELS = np.random.randint(
    0,
    2,
    size=(BATCHES, BATCH_SIZE),
).astype(np.float32)
OUTPUT_PREDS = np.random.uniform(size=(BATCHES, BATCH_SIZE))
OUTPUT_PREDS_F16 = OUTPUT_PREDS.astype(jnp.float16)
OUTPUT_PREDS_F32 = OUTPUT_PREDS.astype(jnp.float32)
OUTPUT_PREDS_BF16 = OUTPUT_PREDS.astype(jnp.bfloat16)
OUTPUT_LABELS_BS1 = np.random.randint(
    0,
    2,
    size=(BATCHES, 1),
).astype(np.float32)
OUTPUT_PREDS_BS1 = np.random.uniform(size=(BATCHES, 1)).astype(np.float32)
SAMPLE_WEIGHTS = np.tile(
    [0.5, 1, 0, 0, 0, 0, 0, 0],
    (BATCHES, 1),
).astype(np.float32)
NUM_CLASSES = 5
MC_LABELS_INT = np.random.randint(
    0, NUM_CLASSES, size=(BATCHES, BATCH_SIZE)
).astype(np.int32)
MC_LABELS_OH = np.eye(NUM_CLASSES)[MC_LABELS_INT].astype(np.float32)
MC_PREDS = np.random.uniform(size=(BATCHES, BATCH_SIZE, NUM_CLASSES)).astype(
    np.float32
)
MC_PREDS_F16 = MC_PREDS.astype(jnp.float16)
MC_PREDS_BF16 = MC_PREDS.astype(jnp.bfloat16)


class ClassificationMetricsTest(parameterized.TestCase):

  def test_precision_empty(self):
    """Tests the `empty` method of the `Precision` class."""
    m = metrax.Precision.empty()
    self.assertEqual(m.true_positives, jnp.array(0, jnp.float32))
    self.assertEqual(m.false_positives, jnp.array(0, jnp.float32))

  def test_recall_empty(self):
    """Tests the `empty` method of the `Recall` class."""
    m = metrax.Recall.empty()
    self.assertEqual(m.true_positives, jnp.array(0, jnp.float32))
    self.assertEqual(m.false_negatives, jnp.array(0, jnp.float32))

  def test_aucpr_empty(self):
    """Tests the `empty` method of the `AUCPR` class."""
    m = metrax.AUCPR.empty()
    expected_zeros = jnp.zeros((200,), jnp.float32)
    np.testing.assert_array_equal(m.true_positives, expected_zeros)
    np.testing.assert_array_equal(m.false_positives, expected_zeros)
    np.testing.assert_array_equal(m.false_negatives, expected_zeros)
    self.assertEqual(m.true_positives.dtype, jnp.float32)
    self.assertEqual(m.false_positives.dtype, jnp.float32)
    self.assertEqual(m.false_negatives.dtype, jnp.float32)
    self.assertEqual(m.num_thresholds, 200)
    empty_result = m.compute()
    self.assertEqual(empty_result, jnp.array(0.0, jnp.float32))
    self.assertFalse(np.signbit(empty_result))

    m_custom = metrax.AUCPR.empty_with_thresholds(num_thresholds=100)
    expected_custom_zeros = jnp.zeros((100,), jnp.float32)
    np.testing.assert_array_equal(
        m_custom.true_positives, expected_custom_zeros
    )
    np.testing.assert_array_equal(
        m_custom.false_positives, expected_custom_zeros
    )
    np.testing.assert_array_equal(
        m_custom.false_negatives, expected_custom_zeros
    )
    self.assertEqual(m_custom.num_thresholds, 100)
    custom_result = m_custom.compute()
    self.assertEqual(custom_result, jnp.array(0.0, jnp.float32))
    self.assertFalse(np.signbit(custom_result))

    with self.assertRaisesRegex(
        ValueError, 'num_thresholds must be at least 2'
    ):
      metrax.AUCPR.empty_with_thresholds(num_thresholds=1)
    with self.assertRaisesRegex(
        ValueError, 'num_thresholds must be at least 2'
    ):
      metrax.AUCPR.empty_with_thresholds(num_thresholds=0)

  def test_aucroc_empty(self):
    """Tests the `empty` method of the `AUCROC` class."""
    m = metrax.AUCROC.empty()
    expected_zeros = jnp.zeros((200,), jnp.float32)
    np.testing.assert_array_equal(m.true_positives, expected_zeros)
    np.testing.assert_array_equal(m.true_negatives, expected_zeros)
    np.testing.assert_array_equal(m.false_positives, expected_zeros)
    np.testing.assert_array_equal(m.false_negatives, expected_zeros)
    self.assertEqual(m.true_positives.dtype, jnp.float32)
    self.assertEqual(m.true_negatives.dtype, jnp.float32)
    self.assertEqual(m.false_positives.dtype, jnp.float32)
    self.assertEqual(m.false_negatives.dtype, jnp.float32)
    self.assertEqual(m.num_thresholds, 200)
    empty_result = m.compute()
    self.assertEqual(empty_result, jnp.array(0.0, jnp.float32))
    self.assertFalse(np.signbit(empty_result))

    m_custom = metrax.AUCROC.empty_with_thresholds(num_thresholds=100)
    expected_custom_zeros = jnp.zeros((100,), jnp.float32)
    np.testing.assert_array_equal(
        m_custom.true_positives, expected_custom_zeros
    )
    np.testing.assert_array_equal(
        m_custom.true_negatives, expected_custom_zeros
    )
    np.testing.assert_array_equal(
        m_custom.false_positives, expected_custom_zeros
    )
    np.testing.assert_array_equal(
        m_custom.false_negatives, expected_custom_zeros
    )
    self.assertEqual(m_custom.num_thresholds, 100)
    custom_result = m_custom.compute()
    self.assertEqual(custom_result, jnp.array(0.0, jnp.float32))
    self.assertFalse(np.signbit(custom_result))

    with self.assertRaisesRegex(
        ValueError, 'num_thresholds must be at least 2'
    ):
      metrax.AUCROC.empty_with_thresholds(num_thresholds=1)
    with self.assertRaisesRegex(
        ValueError, 'num_thresholds must be at least 2'
    ):
      metrax.AUCROC.empty_with_thresholds(num_thresholds=0)

  # Test the empty method for the FBetsScore class
  def test_fbeta_empty(self):
    """Tests the `empty` method of the `FBetaScore` class."""
    m = metrax.FBetaScore.empty()
    self.assertEqual(m.true_positives, jnp.array(0, jnp.float32))
    self.assertEqual(m.false_positives, jnp.array(0, jnp.float32))
    self.assertEqual(m.false_negatives, jnp.array(0, jnp.float32))
    self.assertEqual(m.beta, 1.0)

  def test_binary_accuracy_empty(self):
    """Tests the `empty` method of `BinaryAccuracy`."""
    m = metrax.BinaryAccuracy.empty()
    self.assertEqual(m.total, jnp.array(0, jnp.float32))
    self.assertEqual(m.count, jnp.array(0, jnp.int32))

  def test_categorical_accuracy_empty(self):
    """Tests the `empty` method of `CategoricalAccuracy`."""
    m = metrax.CategoricalAccuracy.empty()
    self.assertEqual(m.total, jnp.array(0, jnp.float32))
    self.assertEqual(m.count, jnp.array(0, jnp.int32))

  def test_sparse_categorical_accuracy_empty(self):
    """Tests the `empty` method of `SparseCategoricalAccuracy`."""
    m = metrax.SparseCategoricalAccuracy.empty()
    self.assertEqual(m.total, jnp.array(0, jnp.float32))
    self.assertEqual(m.count, jnp.array(0, jnp.int32))

  def test_top_k_categorical_accuracy_empty(self):
    """Tests the `empty` method of `TopKCategoricalAccuracy`."""
    m = metrax.TopKCategoricalAccuracy.empty()
    self.assertEqual(m.total, jnp.array(0, jnp.float32))
    self.assertEqual(m.count, jnp.array(0, jnp.int32))

  def test_sparse_top_k_categorical_accuracy_empty(self):
    """Tests the `empty` method of `SparseTopKCategoricalAccuracy`."""
    m = metrax.SparseTopKCategoricalAccuracy.empty()
    self.assertEqual(m.total, jnp.array(0, jnp.float32))
    self.assertEqual(m.count, jnp.array(0, jnp.int32))

  def test_binary_calibration_error_empty(self):
    """Tests the `empty` method of `BinaryCalibrationError`."""
    m = metrax.BinaryCalibrationError.empty()
    self.assertEqual(m.acc_sum, jnp.array(0, jnp.float32))
    self.assertEqual(m.conf_sum, jnp.array(0, jnp.float32))
    self.assertEqual(m.count_bin, jnp.array(0, jnp.float32))
    self.assertEqual(m.n_bins, 15)
    self.assertEqual(m.norm, 'l1')
    self.assertEqual(m.compute(), jnp.array(0.0, jnp.float32))

  def test_multiclass_calibration_error_empty(self):
    """Tests the `empty` method of `MulticlassCalibrationError`."""
    m = metrax.MulticlassCalibrationError.empty()
    self.assertEqual(m.acc_sum, jnp.array(0, jnp.float32))
    self.assertEqual(m.conf_sum, jnp.array(0, jnp.float32))
    self.assertEqual(m.count_bin, jnp.array(0, jnp.float32))
    self.assertEqual(m.n_bins, 15)
    self.assertEqual(m.norm, 'l1')
    self.assertEqual(m.compute(), jnp.array(0.0, jnp.float32))

  @parameterized.product(
      prediction_column=(False, True),
      label_column=(False, True),
      weights_layout=('none', 'flat', 'column'),
  )
  def test_accuracy_trailing_unit_dimensions(
      self, prediction_column, label_column, weights_layout
  ):
    predictions = jnp.array([1, 1, 1, 0])
    labels = jnp.array([1, 0, 1, 0])
    weights = jnp.array([1.0, 2.0, 3.0, 4.0])
    if prediction_column:
      predictions = predictions[:, None]
    if label_column:
      labels = labels[:, None]
    if weights_layout == 'none':
      weights = None
    elif weights_layout == 'column':
      weights = weights[:, None]
    metric = metrax.Accuracy.from_model_output(predictions, labels, weights)
    expected = 0.75 if weights_layout == 'none' else 0.8
    np.testing.assert_allclose(metric.compute(), expected)

  @parameterized.named_parameters(
      ('basic_f16', OUTPUT_LABELS, OUTPUT_PREDS_F16, SAMPLE_WEIGHTS),
      ('basic_f32', OUTPUT_LABELS, OUTPUT_PREDS_F32, SAMPLE_WEIGHTS),
      ('basic_bf16', OUTPUT_LABELS, OUTPUT_PREDS_BF16, SAMPLE_WEIGHTS),
      ('batch_size_one', OUTPUT_LABELS_BS1, OUTPUT_PREDS_BS1, None),
  )
  def test_accuracy(self, y_true, y_pred, sample_weights):
    """Test that `Accuracy` metric computes correct values."""
    if sample_weights is None:
      sample_weights = np.ones_like(y_true)
    metrax_accuracy = metrax.Accuracy.empty()
    keras_accuracy = keras.metrics.Accuracy()
    for labels, logits, weights in zip(y_true, y_pred, sample_weights):
      update = metrax.Accuracy.from_model_output(
          predictions=logits,
          labels=labels,
          sample_weights=weights,
      )
      metrax_accuracy = metrax_accuracy.merge(update)
      keras_accuracy.update_state(labels, logits, weights)

    # Use lower tolerance for lower precision dtypes.
    atol = rtol = 1e-2 if y_true.dtype in (jnp.float16, jnp.bfloat16) else 1e-5
    np.testing.assert_allclose(
        metrax_accuracy.compute(),
        keras_accuracy.result(),
        rtol=rtol,
        atol=atol,
    )

  @parameterized.named_parameters(
      ('basic_f16', OUTPUT_LABELS, OUTPUT_PREDS_F16, 0.5),
      ('high_threshold_f16', OUTPUT_LABELS, OUTPUT_PREDS_F16, 0.7),
      ('low_threshold_f16', OUTPUT_LABELS, OUTPUT_PREDS_F16, 0.1),
      ('basic_f32', OUTPUT_LABELS, OUTPUT_PREDS_F32, 0.5),
      ('high_threshold_f32', OUTPUT_LABELS, OUTPUT_PREDS_F32, 0.7),
      ('low_threshold_f32', OUTPUT_LABELS, OUTPUT_PREDS_F32, 0.1),
      ('basic_bf16', OUTPUT_LABELS, OUTPUT_PREDS_BF16, 0.5),
      ('high_threshold_bf16', OUTPUT_LABELS, OUTPUT_PREDS_BF16, 0.7),
      ('low_threshold_bf16', OUTPUT_LABELS, OUTPUT_PREDS_BF16, 0.1),
      ('batch_size_one', OUTPUT_LABELS_BS1, OUTPUT_PREDS_BS1, 0.5),
  )
  def test_precision(self, y_true, y_pred, threshold):
    """Test that `Precision` metric computes correct values."""
    y_true = y_true.reshape((-1,))
    y_pred = jnp.where(y_pred.reshape((-1,)) >= threshold, 1, 0)
    keras_precision = keras.metrics.Precision(thresholds=threshold)
    keras_precision.update_state(y_true, y_pred)
    expected = keras_precision.result()

    metric = None
    for logits, labels in zip(y_pred, y_true):
      update = metrax.Precision.from_model_output(
          predictions=logits,
          labels=labels,
          threshold=threshold,
      )
      metric = update if metric is None else metric.merge(update)

    # Use lower tolerance for lower precision dtypes.
    atol = rtol = 1e-2 if y_true.dtype in (jnp.float16, jnp.bfloat16) else 1e-5
    np.testing.assert_allclose(
        metric.compute(),
        expected,
        rtol=rtol,
        atol=atol,
    )

  @parameterized.named_parameters(
      ('basic', OUTPUT_LABELS, OUTPUT_PREDS, 0.5),
      ('high_threshold', OUTPUT_LABELS, OUTPUT_PREDS, 0.7),
      ('low_threshold', OUTPUT_LABELS, OUTPUT_PREDS, 0.1),
      ('basic_f32', OUTPUT_LABELS, OUTPUT_PREDS_F32, 0.5),
      ('high_threshold_f32', OUTPUT_LABELS, OUTPUT_PREDS_F32, 0.7),
      ('low_threshold_f32', OUTPUT_LABELS, OUTPUT_PREDS_F32, 0.1),
      ('basic_bf16', OUTPUT_LABELS, OUTPUT_PREDS_BF16, 0.5),
      ('high_threshold_bf16', OUTPUT_LABELS, OUTPUT_PREDS_BF16, 0.7),
      ('low_threshold_bf16', OUTPUT_LABELS, OUTPUT_PREDS_BF16, 0.1),
      ('batch_size_one', OUTPUT_LABELS_BS1, OUTPUT_PREDS_BS1, 0.5),
  )
  def test_recall(self, y_true, y_pred, threshold):
    """Test that `Recall` metric computes correct values."""
    y_true = y_true.reshape((-1,))
    y_pred = jnp.where(y_pred.reshape((-1,)) >= threshold, 1, 0)
    keras_recall = keras.metrics.Recall(thresholds=threshold)
    keras_recall.update_state(y_true, y_pred)
    expected = keras_recall.result()

    metric = None
    for logits, labels in zip(y_pred, y_true):
      update = metrax.Recall.from_model_output(
          predictions=logits,
          labels=labels,
          threshold=threshold,
      )
      metric = update if metric is None else metric.merge(update)

    np.testing.assert_allclose(
        metric.compute(),
        expected,
    )

  @parameterized.product(
      inputs=(
          (OUTPUT_LABELS, OUTPUT_PREDS, None),
          (OUTPUT_LABELS_BS1, OUTPUT_PREDS_BS1, None),
          (OUTPUT_LABELS, OUTPUT_PREDS, SAMPLE_WEIGHTS),
      ),
      dtype=(
          jnp.float16,
          jnp.float32,
          jnp.bfloat16,
      ),
  )
  def test_aucpr(self, inputs, dtype):
    """Test that `AUC-PR` Metric computes correct values."""
    y_true, y_pred, sample_weights = inputs
    y_true = y_true.astype(dtype)
    y_pred = y_pred.astype(dtype)
    if sample_weights is None:
      sample_weights = np.ones_like(y_true)

    metric = None
    for labels, logits, weights in zip(y_true, y_pred, sample_weights):
      update = metrax.AUCPR.from_model_output(
          predictions=logits,
          labels=labels,
          sample_weights=weights,
      )
      metric = update if metric is None else metric.merge(update)

    keras_aucpr = keras.metrics.AUC(curve='PR')
    for labels, logits, weights in zip(y_true, y_pred, sample_weights):
      keras_aucpr.update_state(labels, logits, sample_weight=weights)
    expected = keras_aucpr.result()
    # Use lower tolerance for lower precision dtypes.
    atol = rtol = 1e-2 if y_true.dtype in (jnp.float16, jnp.bfloat16) else 1e-5
    np.testing.assert_allclose(
        metric.compute(),
        expected,
        rtol=rtol,
        atol=atol,
    )

  @parameterized.product(
      inputs=(
          (OUTPUT_LABELS, OUTPUT_PREDS, None),
          (OUTPUT_LABELS_BS1, OUTPUT_PREDS_BS1, None),
          (OUTPUT_LABELS, OUTPUT_PREDS, SAMPLE_WEIGHTS),
      ),
      dtype=(
          jnp.float16,
          jnp.float32,
          jnp.bfloat16,
      ),
  )
  def test_aucroc(self, inputs, dtype):
    """Test that `AUC-ROC` Metric computes correct values."""
    y_true, y_pred, sample_weights = inputs
    y_true = y_true.astype(dtype)
    y_pred = y_pred.astype(dtype)
    if sample_weights is None:
      sample_weights = np.ones_like(y_true)

    metric = None
    for labels, logits, weights in zip(y_true, y_pred, sample_weights):
      update = metrax.AUCROC.from_model_output(
          predictions=logits,
          labels=labels,
          sample_weights=weights,
      )
      metric = update if metric is None else metric.merge(update)

    keras_aucroc = keras.metrics.AUC(curve='ROC')
    for labels, logits, weights in zip(y_true, y_pred, sample_weights):
      keras_aucroc.update_state(labels, logits, sample_weight=weights)
    expected = keras_aucroc.result()
    # Use lower tolerance for lower precision dtypes.
    atol = rtol = 1e-2 if y_true.dtype in (jnp.float16, jnp.bfloat16) else 1e-7
    np.testing.assert_allclose(
        metric.compute(),
        expected,
        rtol=rtol,
        atol=atol,
    )

  @parameterized.named_parameters(
      ('aucpr_default', metrax.AUCPR, 'PR', None),
      ('aucpr_custom', metrax.AUCPR, 'PR', 100),
      ('aucroc_default', metrax.AUCROC, 'ROC', None),
      ('aucroc_custom', metrax.AUCROC, 'ROC', 100),
  )
  def test_auc_empty_merge_parity_with_keras(
      self, metric_cls, curve, num_thresholds
  ):
    """Tests that merging from `empty()` matches Keras AUC."""
    if num_thresholds is None:
      metric = metric_cls.empty()
      expected_thresholds = 200
    else:
      metric = metric_cls.empty_with_thresholds(num_thresholds=num_thresholds)
      expected_thresholds = num_thresholds

    keras_auc = keras.metrics.AUC(
        num_thresholds=expected_thresholds, curve=curve
    )
    for labels, logits, weights in zip(
        OUTPUT_LABELS, OUTPUT_PREDS_F32, SAMPLE_WEIGHTS
    ):
      update = metric_cls.from_model_output(
          predictions=logits,
          labels=labels,
          sample_weights=weights,
          num_thresholds=expected_thresholds,
      )
      metric = metric.merge(update)
      keras_auc.update_state(labels, logits, sample_weight=weights)

    np.testing.assert_allclose(
        metric.compute(),
        keras_auc.result(),
        rtol=1e-5,
        atol=1e-5,
    )

  @parameterized.named_parameters(
      ('aucpr_default', metrax.AUCPR, 4, None),
      ('aucpr_custom', metrax.AUCPR, 4, 100),
      ('aucroc_default', metrax.AUCROC, 5, None),
      ('aucroc_custom', metrax.AUCROC, 5, 100),
  )
  def test_auc_pytree_leaf_and_shape_parity(
      self, metric_cls, expected_num_leaves, num_thresholds
  ):
    """Tests pytree leaf count and shapes match between empty and updated."""
    if num_thresholds is None:
      empty_metric = metric_cls.empty()
      expected_thresholds = 200
    else:
      empty_metric = metric_cls.empty_with_thresholds(
          num_thresholds=num_thresholds
      )
      expected_thresholds = num_thresholds
    updated_metric = metric_cls.from_model_output(
        predictions=OUTPUT_PREDS_F32[0],
        labels=OUTPUT_LABELS[0],
        sample_weights=SAMPLE_WEIGHTS[0],
        num_thresholds=expected_thresholds,
    )
    merged_metric = empty_metric.merge(updated_metric)

    self.assertEqual(
        jax.tree_util.tree_structure(empty_metric),
        jax.tree_util.tree_structure(updated_metric),
    )
    self.assertEqual(
        jax.tree_util.tree_structure(empty_metric),
        jax.tree_util.tree_structure(merged_metric),
    )
    empty_leaves = jax.tree_util.tree_leaves(empty_metric)
    updated_leaves = jax.tree_util.tree_leaves(updated_metric)
    merged_leaves = jax.tree_util.tree_leaves(merged_metric)
    self.assertLen(empty_leaves, expected_num_leaves)
    self.assertEqual(
        [jnp.shape(leaf) for leaf in empty_leaves],
        [jnp.shape(leaf) for leaf in updated_leaves],
    )
    self.assertEqual(
        [jnp.shape(leaf) for leaf in empty_leaves],
        [jnp.shape(leaf) for leaf in merged_leaves],
    )
    self.assertEqual(
        [jnp.asarray(leaf).dtype for leaf in empty_leaves],
        [jnp.asarray(leaf).dtype for leaf in merged_leaves],
    )

  @parameterized.named_parameters(
      ('aucpr', metrax.AUCPR),
      ('aucroc', metrax.AUCROC),
  )
  def test_auc_merge_mismatched_num_thresholds_raises(self, metric_cls):
    """Tests that merging AUC metrics with mismatched thresholds raises."""
    empty_default = metric_cls.empty()
    update_custom = metric_cls.from_model_output(
        predictions=OUTPUT_PREDS_F32[0],
        labels=OUTPUT_LABELS[0],
        num_thresholds=100,
    )
    with self.assertRaisesRegex(ValueError, 'num_thresholds'):
      empty_default.merge(update_custom)
    with self.assertRaisesRegex(ValueError, 'num_thresholds'):
      update_custom.merge(empty_default)

  @parameterized.named_parameters(
      ('aucpr_one', metrax.AUCPR, 1),
      ('aucpr_zero', metrax.AUCPR, 0),
      ('aucroc_one', metrax.AUCROC, 1),
      ('aucroc_zero', metrax.AUCROC, 0),
  )
  def test_auc_from_model_output_invalid_num_thresholds_raises(
      self, metric_cls, num_thresholds
  ):
    """Tests that `from_model_output` rejects `num_thresholds < 2`."""
    with self.assertRaisesRegex(
        ValueError, 'num_thresholds must be at least 2'
    ):
      metric_cls.from_model_output(
          predictions=OUTPUT_PREDS_F32[0],
          labels=OUTPUT_LABELS[0],
          num_thresholds=num_thresholds,
      )

  @parameterized.named_parameters(
      ('aucpr_default_weighted', metrax.AUCPR, 'PR', 200, True),
      ('aucpr_custom_weighted', metrax.AUCPR, 'PR', 100, True),
      ('aucpr_default_unweighted', metrax.AUCPR, 'PR', 200, False),
      ('aucroc_default_weighted', metrax.AUCROC, 'ROC', 200, True),
      ('aucroc_custom_weighted', metrax.AUCROC, 'ROC', 100, True),
      ('aucroc_default_unweighted', metrax.AUCROC, 'ROC', 200, False),
  )
  def test_auc_jit_scan_and_compute(
      self, metric_cls, curve, num_thresholds, use_weights
  ):
    """Tests `empty()` + `merge()` + `compute()` inside `jax.jit` and `scan`."""

    @jax.jit
    def scan_and_compute(preds, labels, weights):
      def step(carry, batch):
        batch_preds, batch_labels, batch_weights = batch
        update = metric_cls.from_model_output(
            predictions=batch_preds,
            labels=batch_labels,
            sample_weights=batch_weights if use_weights else None,
            num_thresholds=num_thresholds,
        )
        return carry.merge(update), None

      if num_thresholds == 200:
        init_metric = metric_cls.empty()
      else:
        init_metric = metric_cls.empty_with_thresholds(
            num_thresholds=num_thresholds
        )
      final_metric, _ = jax.lax.scan(
          step,
          init_metric,
          (preds, labels, weights),
      )
      return final_metric.compute()

    preds = jnp.asarray(OUTPUT_PREDS_F32)
    labels = jnp.asarray(OUTPUT_LABELS)
    weights = jnp.asarray(SAMPLE_WEIGHTS)
    result = scan_and_compute(preds, labels, weights)

    keras_auc = keras.metrics.AUC(num_thresholds=num_thresholds, curve=curve)
    sample_weights = (
        SAMPLE_WEIGHTS if use_weights else np.ones_like(OUTPUT_LABELS)
    )
    for y_true, y_pred, batch_weights in zip(
        OUTPUT_LABELS, OUTPUT_PREDS_F32, sample_weights
    ):
      keras_auc.update_state(y_true, y_pred, sample_weight=batch_weights)

    np.testing.assert_allclose(result, keras_auc.result(), rtol=1e-5, atol=1e-5)

    empty_result = scan_and_compute(preds[:0], labels[:0], weights[:0])
    self.assertEqual(empty_result, jnp.array(0.0, jnp.float32))
    self.assertFalse(np.signbit(empty_result))

  # Testing function for F-Beta classification
  # name, output true, output prediction, threshold, beta
  @parameterized.named_parameters(
      ('basic_f16_beta_1.0', OUTPUT_LABELS, OUTPUT_PREDS_F16, 0.5, 1.0),
      ('basic_f32_beta_1.0', OUTPUT_LABELS, OUTPUT_PREDS_F32, 0.5, 1.0),
      (
          'low_threshold_f32_beta_1.0',
          OUTPUT_LABELS,
          OUTPUT_PREDS_F32,
          0.1,
          1.0,
      ),
      (
          'high_threshold_bf16_beta_1.0',
          OUTPUT_LABELS,
          OUTPUT_PREDS_BF16,
          0.7,
          1.0,
      ),
      (
          'batch_size_one_beta_1.0',
          OUTPUT_LABELS_BS1,
          OUTPUT_PREDS_BS1,
          0.5,
          1.0,
      ),
      (
          'high_threshold_f16_beta_2.0',
          OUTPUT_LABELS,
          OUTPUT_PREDS_F16,
          0.7,
          2.0,
      ),
      (
          'high_threshold_f32_beta_2.0',
          OUTPUT_LABELS,
          OUTPUT_PREDS_F32,
          0.7,
          2.0,
      ),
      (
          'low_threshold_bf16_beta_2.0',
          OUTPUT_LABELS,
          OUTPUT_PREDS_BF16,
          0.1,
          2.0,
      ),
      ('low_threshold_f16_beta_3.0', OUTPUT_LABELS, OUTPUT_PREDS_F16, 0.1, 3.0),
      ('basic_bf16_beta_3.0', OUTPUT_LABELS, OUTPUT_PREDS_BF16, 0.5, 3.0),
  )
  def test_fbetascore(self, y_true, y_pred, threshold, beta):
    # Define the Keras FBeta class to be tested against
    keras_fbeta = keras.metrics.FBetaScore(beta=beta, threshold=threshold)
    keras_fbeta.update_state(y_true, y_pred)
    expected = keras_fbeta.result()

    # Calculate the F-beta score using the metrax variant
    metric = metrax.FBetaScore
    metric = metric.from_model_output(y_pred, y_true, beta, threshold)

    # Use lower tolerance for lower precision dtypes.
    atol = rtol = 1e-2 if y_true.dtype in (jnp.float16, jnp.bfloat16) else 1e-5
    np.testing.assert_allclose(
        metric.compute(),
        expected,
        rtol=rtol,
        atol=atol,
    )

  def test_fbeta_default_init(self):
    """Test usage of FBetaScore with default beta (should be 1.0)."""
    y_true = jnp.array([1, 0, 1, 0], dtype=jnp.float32)
    y_pred = jnp.array([1, 0, 0, 1], dtype=jnp.float32)

    # Init without beta argument
    metric = metrax.FBetaScore.from_model_output(
        predictions=y_pred,
        labels=y_true,
    )

    # Should default to beta=1.0 (F1 Score)
    self.assertEqual(metric.beta, 1.0)

    # Calculate expected F1
    # TP=1 (idx 0), FP=1 (idx 3), FN=1 (idx 2)
    # Precision = 1/2, Recall = 1/2
    # F1 = 2 * (0.5 * 0.5) / (0.5 + 0.5) = 0.5
    self.assertAlmostEqual(metric.compute(), 0.5)

  @parameterized.named_parameters(
      ('f16', OUTPUT_LABELS, OUTPUT_PREDS_F16, SAMPLE_WEIGHTS, 0.5),
      ('high_f16', OUTPUT_LABELS, OUTPUT_PREDS_F16, SAMPLE_WEIGHTS, 0.7),
      ('low_f16', OUTPUT_LABELS, OUTPUT_PREDS_F16, SAMPLE_WEIGHTS, 0.1),
      ('f32', OUTPUT_LABELS, OUTPUT_PREDS_F32, SAMPLE_WEIGHTS, 0.5),
      ('high_f32', OUTPUT_LABELS, OUTPUT_PREDS_F32, SAMPLE_WEIGHTS, 0.7),
      ('low_f32', OUTPUT_LABELS, OUTPUT_PREDS_F32, SAMPLE_WEIGHTS, 0.1),
      ('bf16', OUTPUT_LABELS, OUTPUT_PREDS_BF16, SAMPLE_WEIGHTS, 0.5),
      ('bs_one', OUTPUT_LABELS_BS1, OUTPUT_PREDS_BS1, None, 0.5),
  )
  def test_binary_accuracy(self, y_true, y_pred, sample_weights, threshold):
    """Test that `BinaryAccuracy` metric computes correct values."""
    if sample_weights is None:
      sample_weights = np.ones_like(y_true)
    metrax_metric = metrax.BinaryAccuracy.empty()
    keras_metric = keras.metrics.BinaryAccuracy(threshold=threshold)
    for labels, logits, weights in zip(y_true, y_pred, sample_weights):
      update = metrax.BinaryAccuracy.from_model_output(
          predictions=logits,
          labels=labels,
          sample_weights=weights,
          threshold=threshold,
      )
      metrax_metric = metrax_metric.merge(update)
      keras_metric.update_state(labels, logits, weights)

    atol = rtol = 1e-2 if y_pred.dtype in (jnp.float16, jnp.bfloat16) else 1e-5
    np.testing.assert_allclose(
        metrax_metric.compute(),
        keras_metric.result(),
        rtol=rtol,
        atol=atol,
    )

  def test_binary_accuracy_broadcasting(self):
    """Test that `BinaryAccuracy` correctly squeezes mismatching trailing 1s."""
    # predictions: (B, 1), labels: (B,), sample_weights: (B,)
    preds2d = jnp.array([[0.1], [0.8], [0.9], [0.2]])
    labels1d = jnp.array([0.0, 1.0, 0.0, 0.0])
    weights1d = jnp.array([1.0, 2.0, 1.0, 1.0])

    m = metrax.BinaryAccuracy.from_model_output(
        predictions=preds2d,
        labels=labels1d,
        sample_weights=weights1d,
    )
    np.testing.assert_allclose(m.compute(), 0.8)

    # predictions: (B,), labels: (B, 1), sample_weights: (B, 1)
    preds1d = jnp.array([0.1, 0.8, 0.9, 0.2])
    labels2d = jnp.array([[0.0], [1.0], [0.0], [0.0]])
    weights2d = jnp.array([[1.0], [2.0], [1.0], [1.0]])

    m2 = metrax.BinaryAccuracy.from_model_output(
        predictions=preds1d,
        labels=labels2d,
        sample_weights=weights2d,
    )
    np.testing.assert_allclose(m2.compute(), 0.8)

    # predictions: (B, 1), labels: (B, 1), sample_weights: (B, 1)
    preds2d_all = jnp.array([[0.1], [0.8], [0.9], [0.2]])
    labels2d_all = jnp.array([[0.0], [1.0], [0.0], [0.0]])
    weights2d_all = jnp.array([[1.0], [2.0], [1.0], [1.0]])

    m3 = metrax.BinaryAccuracy.from_model_output(
        predictions=preds2d_all,
        labels=labels2d_all,
        sample_weights=weights2d_all,
    )
    np.testing.assert_allclose(m3.compute(), 0.8)

  @parameterized.named_parameters(
      ('f16', MC_LABELS_OH, MC_PREDS_F16, SAMPLE_WEIGHTS),
      ('f32', MC_LABELS_OH, MC_PREDS, SAMPLE_WEIGHTS),
      ('bf16', MC_LABELS_OH, MC_PREDS_BF16, None),
  )
  def test_categorical_accuracy(self, y_true, y_pred, sample_weights):
    """Test that `CategoricalAccuracy` metric computes correct values."""
    if sample_weights is None:
      sample_weights = np.ones((BATCHES, BATCH_SIZE), dtype=np.float32)
    metrax_metric = metrax.CategoricalAccuracy.empty()
    keras_metric = keras.metrics.CategoricalAccuracy()
    for labels, logits, weights in zip(y_true, y_pred, sample_weights):
      update = metrax.CategoricalAccuracy.from_model_output(
          predictions=logits,
          labels=labels,
          sample_weights=weights,
      )
      metrax_metric = metrax_metric.merge(update)
      keras_metric.update_state(labels, logits, weights)

    atol = rtol = 1e-2 if y_pred.dtype in (jnp.float16, jnp.bfloat16) else 1e-5
    np.testing.assert_allclose(
        metrax_metric.compute(),
        keras_metric.result(),
        rtol=rtol,
        atol=atol,
    )

  @parameterized.named_parameters(
      ('f16', MC_LABELS_INT, MC_PREDS_F16, SAMPLE_WEIGHTS),
      ('f32', MC_LABELS_INT, MC_PREDS, SAMPLE_WEIGHTS),
      ('bf16', MC_LABELS_INT, MC_PREDS_BF16, None),
  )
  def test_sparse_categorical_accuracy(self, y_true, y_pred, sample_weights):
    """Test that `SparseCategoricalAccuracy` computes correct values."""
    if sample_weights is None:
      sample_weights = np.ones((BATCHES, BATCH_SIZE), dtype=np.float32)
    metrax_metric = metrax.SparseCategoricalAccuracy.empty()
    keras_metric = keras.metrics.SparseCategoricalAccuracy()
    for labels, logits, weights in zip(y_true, y_pred, sample_weights):
      update = metrax.SparseCategoricalAccuracy.from_model_output(
          predictions=logits,
          labels=labels,
          sample_weights=weights,
      )
      metrax_metric = metrax_metric.merge(update)
      keras_metric.update_state(labels, logits, weights)

    atol = rtol = 1e-2 if y_pred.dtype in (jnp.float16, jnp.bfloat16) else 1e-5
    np.testing.assert_allclose(
        metrax_metric.compute(),
        keras_metric.result(),
        rtol=rtol,
        atol=atol,
    )

  @parameterized.product(
      inputs=(
          (MC_LABELS_OH, MC_PREDS_F16, SAMPLE_WEIGHTS),
          (MC_LABELS_OH, MC_PREDS, SAMPLE_WEIGHTS),
          (MC_LABELS_OH, MC_PREDS_BF16, None),
      ),
      k=(1, 3, 5),
  )
  def test_top_k_categorical_accuracy(self, inputs, k):
    """Test that `TopKCategoricalAccuracy` computes correct values."""
    y_true, y_pred, sample_weights = inputs
    if sample_weights is None:
      sample_weights = np.ones((BATCHES, BATCH_SIZE), dtype=np.float32)
    metrax_metric = metrax.TopKCategoricalAccuracy.empty()
    keras_metric = keras.metrics.TopKCategoricalAccuracy(k=k)
    for labels, logits, weights in zip(y_true, y_pred, sample_weights):
      update = metrax.TopKCategoricalAccuracy.from_model_output(
          predictions=logits,
          labels=labels,
          sample_weights=weights,
          k=k,
      )
      metrax_metric = metrax_metric.merge(update)
      keras_metric.update_state(labels, logits, weights)

    atol = rtol = 1e-2 if y_pred.dtype in (jnp.float16, jnp.bfloat16) else 1e-5
    np.testing.assert_allclose(
        metrax_metric.compute(),
        keras_metric.result(),
        rtol=rtol,
        atol=atol,
    )

  def test_top_k_categorical_accuracy_invalid_inputs(self):
    """Test `TopKCategoricalAccuracy` raises on invalid `k`."""
    with self.assertRaises(ValueError):
      metrax.TopKCategoricalAccuracy.from_model_output(
          predictions=MC_PREDS[0],
          labels=MC_LABELS_OH[0],
          k=NUM_CLASSES + 1,
      )

  @parameterized.product(
      inputs=(
          (MC_LABELS_INT, MC_PREDS_F16, SAMPLE_WEIGHTS),
          (MC_LABELS_INT, MC_PREDS, SAMPLE_WEIGHTS),
          (MC_LABELS_INT, MC_PREDS_BF16, None),
          (MC_LABELS_INT[..., None], MC_PREDS, SAMPLE_WEIGHTS),
      ),
      k=(1, 3, 5),
  )
  def test_sparse_top_k_categorical_accuracy(self, inputs, k):
    """Test that `SparseTopKCategoricalAccuracy` computes correct values."""
    y_true, y_pred, sample_weights = inputs
    if sample_weights is None:
      sample_weights = np.ones((BATCHES, BATCH_SIZE), dtype=np.float32)
    metrax_metric = metrax.SparseTopKCategoricalAccuracy.empty()
    keras_metric = keras.metrics.SparseTopKCategoricalAccuracy(k=k)
    for labels, logits, weights in zip(y_true, y_pred, sample_weights):
      update = metrax.SparseTopKCategoricalAccuracy.from_model_output(
          predictions=logits,
          labels=labels,
          sample_weights=weights,
          k=k,
      )
      metrax_metric = metrax_metric.merge(update)
      keras_metric.update_state(labels, logits, weights)

    atol = rtol = 1e-2 if y_pred.dtype in (jnp.float16, jnp.bfloat16) else 1e-5
    np.testing.assert_allclose(
        metrax_metric.compute(),
        keras_metric.result(),
        rtol=rtol,
        atol=atol,
    )

  def test_sparse_top_k_categorical_accuracy_invalid_inputs(self):
    """Test `SparseTopKCategoricalAccuracy` raises on invalid `k`."""
    with self.assertRaises(ValueError):
      metrax.SparseTopKCategoricalAccuracy.from_model_output(
          predictions=MC_PREDS[0],
          labels=MC_LABELS_INT[0],
          k=NUM_CLASSES + 1,
      )

  @parameterized.product(
      inputs=(
          (OUTPUT_LABELS, OUTPUT_PREDS_F32),
          (OUTPUT_LABELS, OUTPUT_PREDS_F16),
          (OUTPUT_LABELS, OUTPUT_PREDS_BF16),
          (OUTPUT_LABELS_BS1, OUTPUT_PREDS_BS1),
          (OUTPUT_LABELS, OUTPUT_PREDS_F32 * 4.0 - 2.0),
      ),
      n_bins=(2, 10, 15),
      norm=('l1', 'l2', 'max'),
  )
  def test_binary_calibration_error(self, inputs, n_bins, norm):
    """Test that `BinaryCalibrationError` matches TorchMetrics."""
    y_true, y_pred = inputs
    metrax_metric = metrax.BinaryCalibrationError.empty()
    tm_metric = torchmetrics.classification.BinaryCalibrationError(
        n_bins=n_bins, norm=norm
    )
    for labels, preds in zip(y_true, y_pred):
      update = metrax.BinaryCalibrationError.from_model_output(
          predictions=preds,
          labels=labels,
          n_bins=n_bins,
          norm=norm,
      )
      metrax_metric = metrax_metric.merge(update)
      tm_metric.update(
          torch.from_numpy(np.asarray(preds, dtype=np.float32)),
          torch.from_numpy(np.asarray(labels, dtype=np.int64)),
      )

    atol = rtol = 1e-2 if y_pred.dtype in (jnp.float16, jnp.bfloat16) else 1e-5
    np.testing.assert_allclose(
        metrax_metric.compute(),
        tm_metric.compute().numpy(),
        rtol=rtol,
        atol=atol,
    )

  def test_binary_calibration_error_invalid_inputs(self):
    """Tests validation of inputs in `BinaryCalibrationError`."""
    preds = jnp.array([0.2, 0.8], dtype=jnp.float32)
    labels = jnp.array([0, 1], dtype=jnp.int32)
    with self.assertRaises(ValueError):
      metrax.BinaryCalibrationError.from_model_output(preds, labels, n_bins=0)
    with self.assertRaises(ValueError):
      metrax.BinaryCalibrationError.from_model_output(
          preds, labels, norm='invalid'
      )

  @parameterized.product(
      case=(
          (
              'boundary_zero_and_one',
              [1.0, 1.0, 1.0, 1.0, 0.0],
              [0, 0, 1, 1, 1],
              2,
          ),
          (
              'exact_bin_edges',
              [0.0, 0.25, 0.5, 0.75, 1.0],
              [0, 0, 1, 1, 1],
              4,
          ),
          ('logits_with_boundaries', [-2.0, 0.0, 1.0, 2.0], [0, 0, 1, 1], 4),
          ('saturated_logits', [30.0, 0.7], [0, 1], 2),
          ('single_bin', [0.1, 0.4, 0.6, 0.9], [0, 1, 0, 1], 1),
          ('sparse_empty_bins', [0.72, 0.75, 0.78], [1, 1, 0], 10),
          ('perfect_calibration', [0.0, 0.0, 1.0, 1.0], [0, 0, 1, 1], 2),
          (
              'multidim_inputs',
              [[[0.1, 0.5], [0.9, 1.0]], [[0.0, 0.3], [0.7, 0.8]]],
              [[[0, 1], [1, 1]], [[0, 0], [1, 0]]],
              5,
          ),
      ),
      norm=('l1', 'l2', 'max'),
  )
  def test_binary_calibration_error_edge_cases(self, case, norm):
    """Tests `BinaryCalibrationError` edge cases against TorchMetrics."""
    _, preds, labels, n_bins = case
    preds_arr = np.asarray(preds, dtype=np.float32)
    labels_arr = np.asarray(labels, dtype=np.int64)

    metrax_metric = metrax.BinaryCalibrationError.from_model_output(
        predictions=jnp.asarray(preds_arr),
        labels=jnp.asarray(labels_arr),
        n_bins=n_bins,
        norm=norm,
    )
    tm_metric = torchmetrics.classification.BinaryCalibrationError(
        n_bins=n_bins, norm=norm
    )
    tm_metric.update(torch.from_numpy(preds_arr), torch.from_numpy(labels_arr))

    np.testing.assert_allclose(
        metrax_metric.compute(),
        tm_metric.compute().numpy(),
        rtol=1e-5,
        atol=1e-5,
    )

  @parameterized.product(
      shapes=(
          ((5,), (5,), (5,)),
          ((5, 1), (5,), (5,)),
          ((5,), (5, 1), (5, 1)),
          ((5, 1), (5, 1), (5,)),
          ((5,), (5,), (5, 1)),
      ),
      norm=('l1', 'l2', 'max'),
  )
  def test_binary_calibration_error_sample_weights(self, shapes, norm):
    """Tests `BinaryCalibrationError` sample_weights and trailing-1 shapes."""
    preds_shape, labels_shape, weights_shape = shapes
    preds = np.array([0.1, 0.4, 0.6, 0.8, 1.0], dtype=np.float32)
    labels = np.array([0, 1, 0, 0, 1], dtype=np.int64)
    weights = np.array([1, 2, 0, 2, 3], dtype=np.int64)

    metrax_metric = metrax.BinaryCalibrationError.from_model_output(
        predictions=jnp.asarray(preds.reshape(preds_shape)),
        labels=jnp.asarray(labels.reshape(labels_shape)),
        sample_weights=jnp.asarray(
            weights.astype(np.float32).reshape(weights_shape)
        ),
        n_bins=2,
        norm=norm,
    )
    tm_metric = torchmetrics.classification.BinaryCalibrationError(
        n_bins=2, norm=norm
    )
    tm_metric.update(
        torch.from_numpy(np.repeat(preds, weights)),
        torch.from_numpy(np.repeat(labels, weights)),
    )

    np.testing.assert_allclose(
        metrax_metric.compute(),
        tm_metric.compute().numpy(),
        rtol=1e-5,
        atol=1e-5,
    )

  @parameterized.product(
      inputs=(
          (MC_LABELS_INT, MC_PREDS),
          (MC_LABELS_INT, MC_PREDS_F16),
          (MC_LABELS_INT, MC_PREDS_BF16),
          (MC_LABELS_INT, MC_PREDS * 4.0 - 2.0),
      ),
      n_bins=(3, 10, 15),
      norm=('l1', 'l2', 'max'),
  )
  def test_multiclass_calibration_error(self, inputs, n_bins, norm):
    """Test that `MulticlassCalibrationError` matches TorchMetrics."""
    y_true, y_pred = inputs
    metrax_metric = metrax.MulticlassCalibrationError.empty()
    tm_metric = torchmetrics.classification.MulticlassCalibrationError(
        num_classes=NUM_CLASSES, n_bins=n_bins, norm=norm
    )
    for labels, preds in zip(y_true, y_pred):
      update = metrax.MulticlassCalibrationError.from_model_output(
          predictions=preds,
          labels=labels,
          n_bins=n_bins,
          norm=norm,
      )
      metrax_metric = metrax_metric.merge(update)
      tm_metric.update(
          torch.from_numpy(np.asarray(preds, dtype=np.float32)),
          torch.from_numpy(np.asarray(labels, dtype=np.int64)),
      )

    atol = rtol = 1e-2 if y_pred.dtype in (jnp.float16, jnp.bfloat16) else 1e-5
    np.testing.assert_allclose(
        metrax_metric.compute(),
        tm_metric.compute().numpy(),
        rtol=rtol,
        atol=atol,
    )

  def test_multiclass_calibration_error_one_hot_and_invalid_inputs(self):
    """Tests one-hot labels and validation in `MulticlassCalibrationError`."""
    m_int = metrax.MulticlassCalibrationError.from_model_output(
        predictions=MC_PREDS[0],
        labels=MC_LABELS_INT[0],
        n_bins=5,
        norm='l1',
    )
    m_oh = metrax.MulticlassCalibrationError.from_model_output(
        predictions=MC_PREDS[0],
        labels=MC_LABELS_OH[0],
        n_bins=5,
        norm='l1',
    )
    np.testing.assert_allclose(m_int.compute(), m_oh.compute(), rtol=1e-6)

    with self.assertRaises(ValueError):
      metrax.MulticlassCalibrationError.from_model_output(
          MC_PREDS[0], MC_LABELS_INT[0], n_bins=0
      )
    with self.assertRaises(ValueError):
      metrax.MulticlassCalibrationError.from_model_output(
          MC_PREDS[0], MC_LABELS_INT[0], norm='invalid'
      )

  @parameterized.parameters('l1', 'l2', 'max')
  def test_multiclass_calibration_error_saturated_logits(self, norm):
    """Tests `MulticlassCalibrationError` parity when softmax rounds to 1.0."""
    preds = np.array([[30.0, 0.0, 0.0], [2.0, 1.0, 0.0]], dtype=np.float32)
    labels = np.array([1, 0], dtype=np.int64)

    metrax_metric = metrax.MulticlassCalibrationError.from_model_output(
        predictions=jnp.asarray(preds),
        labels=jnp.asarray(labels),
        n_bins=2,
        norm=norm,
    )
    tm_metric = torchmetrics.classification.MulticlassCalibrationError(
        num_classes=3, n_bins=2, norm=norm
    )
    tm_metric.update(torch.from_numpy(preds), torch.from_numpy(labels))

    np.testing.assert_allclose(
        metrax_metric.compute(),
        tm_metric.compute().numpy(),
        rtol=1e-5,
        atol=1e-5,
    )


if __name__ == '__main__':
  absltest.main()
