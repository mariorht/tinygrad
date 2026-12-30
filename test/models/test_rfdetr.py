#!/usr/bin/env python
import unittest
import numpy as np
from tinygrad import Tensor
from extra.models.rfdetr import (
  RFDETR, RFDETRConfig, bilinear_grid_sample, gen_sineembed_for_position, position_embedding_sine, postprocess,
)

class TestRFDETR(unittest.TestCase):
  def test_bilinear_grid_sample(self):
    # 1x1x2x2 feature map, grid in [-1,1]: center, out-of-bounds corner, out-of-bounds corner, edge sample
    x = Tensor([[[[1., 2.], [3., 4.]]]])
    grid = Tensor([[[[0., 0.], [-1., -1.]], [[1., 1.], [0., -0.5]]]])
    out = bilinear_grid_sample(x, grid)
    self.assertEqual(out.shape, (1, 1, 2, 2))
    np.testing.assert_allclose(out.numpy().reshape(-1), [2.5, 0.25, 1.0, 1.5], atol=1e-6)
    # out-of-bounds zeros padding must not propagate NaNs from valid pixels
    x_nan = Tensor(np.full((1, 1, 2, 2), np.nan, dtype=np.float32))
    g_oob = Tensor([[[[5., 5.], [-5., -5.]]]])
    self.assertEqual(bilinear_grid_sample(x_nan, g_oob).tolist(), [[[[0.0, 0.0]]]])

  def test_position_encodings(self):
    pe = position_embedding_sine(4, 4, num_pos_feats=8)
    self.assertEqual(pe.shape, (1, 16, 4, 4))
    self.assertTrue(np.isfinite(pe.numpy()).all())
    boxes = Tensor([[[[0.5, 0.5, 0.5, 0.5]]]])  # B=1, N=1, 4
    sine = gen_sineembed_for_position(boxes.reshape(1, 1, 4), dim=128)
    self.assertEqual(sine.shape, (1, 1, 512))
    self.assertTrue(np.isfinite(sine.numpy()).all())

  def test_model_forward_tiny_config(self):
    # tiny variant exercising the same code paths as RF-DETR-Nano (windowed/full DINOv2, C2f projector,
    # two-stage deformable decoder, bbox reparameterization)
    cfg = RFDETRConfig(vit_depth=2, hidden_size=32, vit_heads=2, patch_size=4, num_windows=2,
                       out_feature_indexes=(1, 2), resolution=16, positional_encoding_size=4, hidden_dim=16,
                       projector_blocks=1, dec_layers=2, dim_feedforward=32, sa_nheads=2, ca_nheads=2, dec_n_points=2,
                       num_queries=4, num_select=4, num_classes=4, group_detr=2)
    model = RFDETR(cfg)
    x0, x1 = Tensor.randn(1, 3, 16, 16), Tensor.randn(1, 3, 16, 16)
    out0 = model(x0, return_intermediates=True)
    self.assertEqual(out0["pred_logits"].shape, (1, 4, 5))
    self.assertEqual(out0["pred_boxes"].shape, (1, 4, 4))
    self.assertEqual(len(out0["aux_outputs"]), 1)
    self.assertIn("enc_outputs", out0)
    self.assertTrue(np.isfinite(out0["pred_logits"].numpy()).all())
    self.assertTrue(np.isfinite(out0["pred_boxes"].numpy()).all())
    # batched inference (B=2) must match per-image outputs
    out1 = model(x1)
    out_b = model(x0.cat(x1, dim=0))
    np.testing.assert_allclose(out_b["pred_logits"][0].numpy(), out0["pred_logits"][0].numpy(), atol=1e-5)
    np.testing.assert_allclose(out_b["pred_logits"][1].numpy(), out1["pred_logits"][0].numpy(), atol=1e-5)
    np.testing.assert_allclose(out_b["pred_boxes"][0].numpy(), out0["pred_boxes"][0].numpy(), atol=1e-5)
    np.testing.assert_allclose(out_b["pred_boxes"][1].numpy(), out1["pred_boxes"][0].numpy(), atol=1e-5)

  def test_postprocess(self):
    logits = Tensor([[[2.0, 0.0, -1.0], [0.0, 1.5, 0.0]]])       # (1, 2 queries, 3 classes)
    boxes = Tensor([[[0.5, 0.5, 0.5, 0.5], [0.25, 0.75, 0.2, 0.4]]])  # cxcywh normalized
    res = postprocess({"pred_logits": logits, "pred_boxes": boxes}, image_size=(100, 100), num_select=2)
    np.testing.assert_array_equal(res["labels"], [0, 1])
    np.testing.assert_array_equal(res["query_indices"], [0, 1])
    np.testing.assert_allclose(res["boxes"], [[25, 25, 75, 75], [15, 55, 35, 95]], atol=1e-5)
    self.assertAlmostEqual(float(res["scores"][0]), 1 / (1 + np.exp(-2.0)), places=5)
    self.assertAlmostEqual(float(res["scores"][1]), 1 / (1 + np.exp(-1.5)), places=5)

if __name__ == "__main__":
  unittest.main()
