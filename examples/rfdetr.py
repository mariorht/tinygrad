#!/usr/bin/env python
"""Native RF-DETR inference in tinygrad.

Example:
  python3 examples/rfdetr.py --image cat.jpg
  python3 examples/rfdetr.py --model rf-detr-small --image cat.jpg --threshold 0.4 --output out.jpg
"""
from __future__ import annotations

import argparse
import time

import numpy as np
from PIL import Image, ImageDraw

from tinygrad import Tensor, TinyJit
from tinygrad.helpers import fetch
from extra.models.rfdetr import CONFIGS, MODEL_URLS, RFDETR, RFDETRGraph, postprocess

# COCO category id -> name (ids 0..90 have gaps; predictions are indexed by COCO category id).
# From RF-DETR (Apache-2.0): rfdetr/assets/coco_classes.py
COCO_CLASSES = {
  1: "person", 2: "bicycle", 3: "car", 4: "motorcycle", 5: "airplane", 6: "bus", 7: "train", 8: "truck", 9: "boat",
  10: "traffic light", 11: "fire hydrant", 13: "stop sign", 14: "parking meter", 15: "bench", 16: "bird", 17: "cat",
  18: "dog", 19: "horse", 20: "sheep", 21: "cow", 22: "elephant", 23: "bear", 24: "zebra", 25: "giraffe",
  27: "backpack", 28: "umbrella", 31: "handbag", 32: "tie", 33: "suitcase", 34: "frisbee", 35: "skis",
  36: "snowboard", 37: "sports ball", 38: "kite", 39: "baseball bat", 40: "baseball glove", 41: "skateboard",
  42: "surfboard", 43: "tennis racket", 44: "bottle", 46: "wine glass", 47: "cup", 48: "fork", 49: "knife",
  50: "spoon", 51: "bowl", 52: "banana", 53: "apple", 54: "sandwich", 55: "orange", 56: "broccoli", 57: "carrot",
  58: "hot dog", 59: "pizza", 60: "donut", 61: "cake", 62: "chair", 63: "couch", 64: "potted plant", 65: "bed",
  67: "dining table", 70: "toilet", 72: "tv", 73: "laptop", 74: "mouse", 75: "remote", 76: "keyboard",
  77: "cell phone", 78: "microwave", 79: "oven", 80: "toaster", 81: "sink", 82: "refrigerator", 84: "book",
  85: "clock", 86: "vase", 87: "scissors", 88: "teddy bear", 89: "hair drier", 90: "toothbrush",
}
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
SAMPLE_URL = "https://images.cocodataset.org/val2017/000000039769.jpg"

def preprocess_image(image:Image.Image, resolution:int) -> Tensor:
  """RGB PIL image -> normalized (1,3,H,W) tensor (bilinear half-pixel, no antialias, like RF-DETR.predict)."""
  arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
  x = Tensor(arr.transpose(2, 0, 1)).interpolate(size=(resolution, resolution), mode="linear", align_corners=False)
  x = (x - Tensor(IMAGENET_MEAN).reshape(3, 1, 1)) / Tensor(IMAGENET_STD).reshape(3, 1, 1)
  return x.unsqueeze(0)

def main():
  parser = argparse.ArgumentParser(description="Run RF-DETR natively on tinygrad")
  parser.add_argument("--image", type=str, default=None, help="input image (default: download a COCO sample)")
  parser.add_argument("--model", type=str, default="rf-detr-nano", choices=sorted(CONFIGS), help="model variant")
  parser.add_argument("--weights", type=str, default=None, help="local safetensors weights (default: download)")
  parser.add_argument("--threshold", type=float, default=0.5, help="confidence threshold")
  parser.add_argument("--output", type=str, default=None, help="optional path to save an annotated image")
  parser.add_argument("--fp32", action="store_true", help="disable fp16 Tensor Core weights/matmuls")
  parser.add_argument("--eager", action="store_true", help="disable TinyJit (slower per image, lower first-call latency)")
  parser.add_argument("--cuda-graph", action="store_true", help="replay via a captured CUDA graph (lower per-image latency, CUDA only)")
  args = parser.parse_args()

  image_path = args.image or fetch(SAMPLE_URL)
  image = Image.open(image_path).convert("RGB")
  orig_w, orig_h = image.size

  cfg = CONFIGS[args.model]
  model = RFDETR(cfg)
  weights = args.weights or fetch(MODEL_URLS[cfg.name])
  t0 = time.perf_counter()
  RFDETR.load_weights(model, weights, fp16=not args.fp32)
  t_load = time.perf_counter() - t0

  x = preprocess_image(image, cfg.resolution)
  is_seg = cfg.segmentation_head
  t0 = time.perf_counter()
  if args.cuda_graph:
    x_np = x.numpy()
    runner = RFDETRGraph(model)
    outputs = runner(x_np)
  elif args.eager:
    out = model(x)
    if is_seg:
      Tensor.realize(out["pred_logits"], out["pred_boxes"], out["pred_masks"])
      outputs = (out["pred_logits"], out["pred_boxes"], out["pred_masks"])
    else:
      Tensor.realize(out["pred_logits"], out["pred_boxes"])
      outputs = (out["pred_logits"], out["pred_boxes"])
  else:
    if is_seg:
      @TinyJit
      def run(inp):
        out = model(inp)
        l, b, m = out["pred_logits"].contiguous(), out["pred_boxes"].contiguous(), out["pred_masks"].contiguous()
        Tensor.realize(l, b, m)
        return l, b, m
      logits, boxes_t, masks_t = run(x)
      logits.numpy()
      outputs = (logits, boxes_t, masks_t)
    else:
      @TinyJit
      def run(inp):
        out = model(inp)
        Tensor.realize(out["pred_logits"], out["pred_boxes"])
        return out["pred_logits"], out["pred_boxes"]
      logits, boxes_t = run(x)
      logits.realize()
      outputs = (logits, boxes_t)
  t_fwd = time.perf_counter() - t0
  out_dict = {"pred_logits": outputs[0], "pred_boxes": outputs[1]}
  if is_seg: out_dict["pred_masks"] = outputs[2]

  det = postprocess(out_dict, image_size=(cfg.resolution, cfg.resolution),
                    num_select=cfg.num_select, threshold=args.threshold)
  # boxes come back in model-input pixels; scale to the original image
  boxes = det["boxes"].copy()
  boxes[:, [0, 2]] *= orig_w / cfg.resolution
  boxes[:, [1, 3]] *= orig_h / cfg.resolution

  mask_info = f", {len(det['scores'])} masks" if "masks" in det else ""
  print(f"{cfg.name}: weights {t_load:.2f}s, forward {t_fwd:.2f}s, {len(det['scores'])} detections above {args.threshold}{mask_info}")
  for score, label, box in zip(det["scores"], det["labels"], boxes):
    name = COCO_CLASSES.get(int(label), f"class_{int(label)}")
    print(f"  {name:15s} {score:.3f}  [{box[0]:.1f}, {box[1]:.1f}, {box[2]:.1f}, {box[3]:.1f}]")

  if args.output:
    annotated = image.copy()
    if "masks" in det and len(det["masks"]):
      base = np.asarray(image, dtype=np.float32)
      colors = np.random.default_rng(0).integers(40, 230, size=(len(det["masks"]), 3)).astype(np.float32)
      for mask, color in zip(det["masks"], colors):
        m_img = Image.fromarray(mask.astype(np.uint8) * 255).resize((orig_w, orig_h), Image.Resampling.NEAREST)
        alpha = (np.asarray(m_img, dtype=np.float32) / 255.0)[..., None] * 0.45
        base = base * (1 - alpha) + color[None, None, :] * alpha
      annotated = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(annotated)
    for score, label, box in zip(det["scores"], det["labels"], boxes):
      name = COCO_CLASSES.get(int(label), f"class_{int(label)}")
      draw.rectangle([float(box[0]), float(box[1]), float(box[2]), float(box[3])], outline=(255, 0, 0), width=3)
      draw.text((float(box[0]) + 2, float(box[1]) + 2), f"{name} {score:.2f}", fill=(255, 0, 0))
    annotated.save(args.output)
    print(f"saved annotated image to {args.output}")

if __name__ == "__main__":
  main()
