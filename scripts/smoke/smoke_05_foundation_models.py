#!/usr/bin/env python3
"""Smoke Test 5: real CPU inference with Grounding DINO Tiny and SAM 2.1 Hiera Tiny."""

from __future__ import annotations

import gc
import json
import os
import sys
import time
import traceback
from importlib import metadata
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(SCRIPT_DIR))

import numpy as np  # noqa: E402
import psutil  # noqa: E402
import scene_fixture  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from smoke_common import peak_rss_mib, write_result  # noqa: E402

OUT_DIR = REPO_ROOT / "artifacts/task_1/perception"
COMMAND = "source scripts/env.sh && python3 scripts/smoke/smoke_05_foundation_models.py"
DINO_DIR = REPO_ROOT / "models/huggingface/grounding-dino-tiny"
SAM2_DIR = REPO_ROOT / "models/huggingface/sam2.1-hiera-tiny"
DINO_REVISION = "a2bb814dd30d776dcf7e30523b00659f4f141c71"
SAM2_REVISION = "de431c4043854a71d8101e17995dfe596bf101a5"

BOX_THRESHOLD = 0.25
TEXT_THRESHOLD = 0.25
QUERY_TEXT = "red cube. blue container. yellow block. green block. table."


def _rss_mib() -> float:
    return round(psutil.Process().memory_info().rss / (1024.0 * 1024.0), 2)


def _deduplicate_by_label(detections: list[dict]) -> list[dict]:
    best: dict[str, dict] = {}
    for det in detections:
        label = det["label"].strip().lower()
        if not label:
            continue
        if label not in best or det["confidence"] > best[label]["confidence"]:
            det = dict(det)
            det["label"] = label
            best[label] = det
    return sorted(best.values(), key=lambda item: item["confidence"], reverse=True)


def _draw_detection_overlay(image: Image.Image, detections: list[dict], path: Path) -> None:
    overlay = image.copy()
    draw = ImageDraw.Draw(overlay)
    colors = {
        "red cube": (255, 0, 0),
        "blue container": (0, 128, 255),
        "yellow block": (230, 190, 0),
        "green block": (0, 200, 80),
        "table": (200, 200, 200),
    }
    for det in detections:
        color = colors.get(det["label"], (255, 0, 255))
        x1, y1, x2, y2 = det["bbox_xyxy"]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        caption = f"{det['label']} {det['confidence']:.2f}"
        text_y = max(0.0, y1 - 14.0)
        draw.rectangle([x1, text_y, x1 + 8 * len(caption) + 4, text_y + 14], fill=color)
        draw.text((x1 + 2, text_y + 1), caption, fill=(0, 0, 0))
    overlay.save(path)


def _draw_segmentation_overlay(
    image: Image.Image,
    detections: list[dict],
    best_masks: np.ndarray,
    path: Path,
) -> None:
    base = np.asarray(image.convert("RGB"), dtype=np.float32)
    palette = [
        (255, 64, 64),
        (64, 140, 255),
        (255, 220, 64),
        (64, 220, 120),
        (200, 120, 255),
        (255, 150, 64),
    ]
    overlay = base.copy()
    for index, det in enumerate(detections):
        mask = best_masks[index]
        color = np.asarray(palette[index % len(palette)], dtype=np.float32)
        overlay[mask] = 0.5 * overlay[mask] + 0.5 * color
        ys, xs = np.where(mask)
        if len(xs) > 0:
            x1, y1, x2, y2 = det["bbox_xyxy"]
            overlay_pil = Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8))
            draw = ImageDraw.Draw(overlay_pil)
            draw.rectangle([x1, y1, x2, y2], outline=tuple(int(c) for c in color), width=2)
            draw.text(
                (x1 + 2, max(0.0, y1 - 12.0)), f"{det['label']} mask={len(xs)}px", fill=(0, 0, 0)
            )
            overlay = np.asarray(overlay_pil, dtype=np.float32)
    Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8)).save(path)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    result = {
        "smoke_test": "smoke_05_foundation_models",
        "dependency": "Transformers Grounding DINO Tiny + SAM 2.1 Hiera Tiny",
        "dependency_version": f"transformers {metadata.version('transformers')}, torch {torch.__version__}",
        "command": COMMAND,
        "device_backend": f"CPU (torch.cuda.is_available()={torch.cuda.is_available()})",
        "expected_behavior": (
            "Render a synthetic tabletop RGB image, run real pretrained Grounding DINO Tiny object "
            "detection, then pass real detected boxes to real pretrained SAM 2.1 Hiera Tiny for "
            "segmentation; validate outputs and save evidence."
        ),
        "observed_behavior": "",
        "runtime_sec": None,
        "memory": {},
        "status": "FAIL",
        "errors": [],
        "evidence": ["artifacts/task_1/perception/result.json"],
        "measurements": {},
    }
    try:
        if not DINO_DIR.is_dir():
            raise FileNotFoundError(
                f"Grounding DINO snapshot missing at {DINO_DIR}; run scripts/download_models.sh first."
            )
        if not SAM2_DIR.is_dir():
            raise FileNotFoundError(
                f"SAM 2.1 snapshot missing at {SAM2_DIR}; run scripts/download_models.sh first."
            )
        if torch.cuda.is_available():
            # Device is explicitly CPU in this smoke test; refuse accidental GPU use.
            torch.cuda.set_device(torch.cuda.current_device())

        model, data, _ = scene_fixture.load_scene(OUT_DIR)
        render_out = scene_fixture.render_arrays(model, data)
        rgb = render_out["rgb"]
        input_image_path = OUT_DIR / "input_rgb.png"
        Image.fromarray(rgb).save(input_image_path)
        image = Image.fromarray(rgb).convert("RGB")
        width, height = image.size

        device = torch.device("cpu")
        torch_num_threads = torch.get_num_threads()
        memory_samples: dict = {
            "rss_before_models_mib": _rss_mib(),
            "torch_cuda_available": bool(torch.cuda.is_available()),
            "torch_num_threads": torch_num_threads,
        }

        # ---------------- Stage 1: Grounding DINO Tiny (loaded alone)
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        t_begin = time.perf_counter()
        processor = AutoProcessor.from_pretrained(str(DINO_DIR), local_files_only=True)
        dino_model = AutoModelForZeroShotObjectDetection.from_pretrained(
            str(DINO_DIR), local_files_only=True
        )
        dino_model.to(device)
        dino_model.eval()
        dino_load_sec = time.perf_counter() - t_begin
        rss_after_dino_load = _rss_mib()
        processor_inputs = processor(images=image, text=QUERY_TEXT, return_tensors="pt")
        processor_inputs = {
            key: value.to(device) if hasattr(value, "to") and key == "pixel_values" else value
            for key, value in processor_inputs.items()
        }
        t_infer = time.perf_counter()
        with torch.no_grad():
            dino_outputs = dino_model(**processor_inputs)
        dino_infer_sec = time.perf_counter() - t_infer
        rss_after_dino_infer = _rss_mib()
        post = processor.post_process_grounded_object_detection(
            dino_outputs,
            processor_inputs["input_ids"],
            threshold=BOX_THRESHOLD,
            text_threshold=TEXT_THRESHOLD,
            target_sizes=[image.size[::-1]],
        )[0]
        raw_detections: list[dict] = []
        scores = post["scores"].detach().cpu().numpy()
        boxes = post["boxes"].detach().cpu().numpy()
        labels = post.get("text_labels", post.get("labels"))
        for index in range(len(scores)):
            raw_detections.append(
                {
                    "detection_id": f"det_{index:03d}",
                    "label": str(labels[index]),
                    "confidence": float(scores[index]),
                    "bbox_xyxy": [float(v) for v in boxes[index]],
                }
            )
        detections = _deduplicate_by_label(raw_detections)
        for index, det in enumerate(detections):
            det["detection_id"] = f"det_{index:03d}"
        assert len(detections) >= 1, "Grounding DINO returned no detections"
        for det in detections:
            assert np.isfinite(det["confidence"]) and 0.0 <= det["confidence"] <= 1.0, (
                "invalid confidence"
            )
            x1, y1, x2, y2 = det["bbox_xyxy"]
            assert all(np.isfinite(v) for v in det["bbox_xyxy"]), "non-finite bbox"
            assert 0.0 <= x1 < x2 <= width and 0.0 <= y1 < y2 <= height, (
                f"bounding box out of image bounds: {det['bbox_xyxy']} for {width}x{height}"
            )

        detection_data = {
            "model_id": "IDEA-Research/grounding-dino-tiny",
            "revision": DINO_REVISION,
            "query_text": QUERY_TEXT,
            "box_threshold": BOX_THRESHOLD,
            "text_threshold": TEXT_THRESHOLD,
            "device": "cpu",
            "image_size_wh": [width, height],
            "raw_detection_count": len(raw_detections),
            "deduplicated_detection_count": len(detections),
            "raw_detections": raw_detections,
            "detections": detections,
            "dino_model_load_sec": round(dino_load_sec, 4),
            "dino_inference_sec": round(dino_infer_sec, 4),
            "dino_resized_pixel_values_shape": list(processor_inputs["pixel_values"].shape),
            "rss_after_dino_load_mib": rss_after_dino_load,
            "rss_after_dino_inference_mib": rss_after_dino_infer,
        }
        (OUT_DIR / "detections.json").write_text(
            json.dumps(detection_data, indent=2) + "\n", encoding="utf-8"
        )
        _draw_detection_overlay(image, detections, OUT_DIR / "detection_overlay.png")

        # Release Grounding DINO resources before SAM 2.1 (sequential model residency).
        del dino_outputs, processor_inputs, post, processor, dino_model
        gc.collect()
        if hasattr(torch, "cpu") and hasattr(torch.cpu, "empty_cache"):
            torch.cpu.empty_cache()
        rss_after_dino_release = _rss_mib()

        # ---------------- Stage 2: SAM 2.1 Hiera Tiny (loaded alone)
        from transformers import Sam2Model, Sam2Processor

        t_begin = time.perf_counter()
        sam_processor = Sam2Processor.from_pretrained(str(SAM2_DIR), local_files_only=True)
        sam_model = Sam2Model.from_pretrained(str(SAM2_DIR), local_files_only=True)
        sam_model.to(device)
        sam_model.eval()
        sam_load_sec = time.perf_counter() - t_begin
        rss_after_sam_load = _rss_mib()
        input_boxes = [[det["bbox_xyxy"] for det in detections]]
        sam_inputs = sam_processor(images=image, input_boxes=input_boxes, return_tensors="pt")
        sam_inputs = {
            key: value.to(device) if hasattr(value, "to") and key == "pixel_values" else value
            for key, value in sam_inputs.items()
        }
        t_infer = time.perf_counter()
        with torch.no_grad():
            sam_outputs = sam_model(**sam_inputs)
        sam_infer_sec = time.perf_counter() - t_infer
        rss_after_sam_infer = _rss_mib()
        processed_masks = sam_processor.post_process_masks(
            sam_outputs.pred_masks, sam_inputs["original_sizes"]
        )
        if isinstance(processed_masks, list):
            masks_tensor = processed_masks[0]
        else:
            masks_tensor = processed_masks
        # masks_tensor shape: [num_boxes, num_multimask_outputs, H, W] boolean
        masks_np = masks_tensor.detach().cpu().numpy()
        iou_scores = sam_outputs.iou_scores.detach().cpu().numpy()
        if iou_scores.ndim == 3:
            iou_scores = iou_scores[0]
        if masks_np.ndim == 4:
            mask_dims = masks_np.shape
        else:
            raise AssertionError(f"unexpected SAM 2.1 mask shape: {masks_np.shape}")
        num_boxes = len(detections)
        assert masks_np.shape[0] == num_boxes, "SAM mask batch size does not match number of boxes"
        assert masks_np.shape[2] == height and masks_np.shape[3] == width, (
            f"SAM mask spatial shape {masks_np.shape[2:]} does not match RGB {(height, width)}"
        )

        segmentation_details = []
        best_masks = np.zeros((num_boxes, height, width), dtype=bool)
        for index, det in enumerate(detections):
            box_scores = np.asarray(iou_scores[index], dtype=float)
            assert np.isfinite(box_scores).all(), "non-finite SAM IoU scores"
            best_multimask = int(np.argmax(box_scores))
            mask = np.asarray(masks_np[index, best_multimask], dtype=bool)
            mask_area = int(mask.sum())
            assert mask_area > 0, f"SAM returned an empty mask for {det['label']}"
            best_masks[index] = mask
            x1, y1, x2, y2 = det["bbox_xyxy"]
            expanded = (
                (np.arange(width)[None, :] >= x1 - 4)
                & (np.arange(width)[None, :] <= x2 + 4)
                & (np.arange(height)[:, None] >= y1 - 4)
                & (np.arange(height)[:, None] <= y2 + 4)
            )
            inside_fraction = float((mask & expanded).sum() / mask_area)
            ys, xs = np.where(mask)
            segmentation_details.append(
                {
                    "detection_id": det["detection_id"],
                    "label": det["label"],
                    "box_xyxy": det["bbox_xyxy"],
                    "selected_multimask_index": best_multimask,
                    "multimask_iou_scores": [float(v) for v in box_scores],
                    "mask_area_pixels": mask_area,
                    "mask_area_fraction": float(mask_area / (width * height)),
                    "mask_centroid_xy": [float(xs.mean()), float(ys.mean())],
                    "mask_fraction_inside_box_expanded_4px": inside_fraction,
                }
            )
            assert inside_fraction >= 0.5, (
                f"SAM mask for {det['label']} is poorly aligned with its detection box "
                f"(inside fraction {inside_fraction:.3f})"
            )

        assert int(best_masks.any(axis=0).sum()) > 0, "segmentation masks are empty"
        _draw_segmentation_overlay(
            image, detections, best_masks, OUT_DIR / "segmentation_overlay.png"
        )
        np.savez_compressed(
            OUT_DIR / "masks.npz",
            masks=best_masks,
            labels=np.array([det["label"] for det in detections]),
        )
        segmentation_data = {
            "model_id": "facebook/sam2.1-hiera-tiny",
            "revision": SAM2_REVISION,
            "device": "cpu",
            "image_size_wh": [width, height],
            "input_box_count": num_boxes,
            "raw_masks_shape": list(mask_dims),
            "multimask_outputs": int(mask_dims[1]),
            "sam_model_load_sec": round(sam_load_sec, 4),
            "sam_inference_sec": round(sam_infer_sec, 4),
            "rss_after_sam_load_mib": rss_after_sam_load,
            "rss_after_sam_inference_mib": rss_after_sam_infer,
            "masks": segmentation_details,
            "note": (
                "Transformers loads the sam2.1-hiera-tiny checkpoint (config architecture Sam2VideoModel) "
                "through Sam2Model for single-image box-conditioned segmentation; a config/model-type warning "
                "was observed and inference produced valid masks."
            ),
        }
        (OUT_DIR / "segmentation.json").write_text(
            json.dumps(segmentation_data, indent=2) + "\n", encoding="utf-8"
        )
        del sam_outputs, sam_inputs, processed_masks, sam_processor, sam_model
        gc.collect()
        rss_after_sam_release = _rss_mib()

        memory_samples.update(
            {
                "rss_after_dino_release_mib": rss_after_dino_release,
                "rss_after_sam_load_mib": rss_after_sam_load,
                "rss_after_sam_inference_mib": rss_after_sam_infer,
                "rss_after_sam_release_mib": rss_after_sam_release,
                "peak_process_rss_mib": peak_rss_mib(),
                "gpu_memory_peak_mib": None,
                "gpu_memory_note": "CPU-only inference; GPU memory not used",
            }
        )
        result["evidence"].extend(
            [
                "artifacts/task_1/perception/input_rgb.png",
                "artifacts/task_1/perception/detection_overlay.png",
                "artifacts/task_1/perception/segmentation_overlay.png",
                "artifacts/task_1/perception/detections.json",
                "artifacts/task_1/perception/segmentation.json",
                "artifacts/task_1/perception/masks.npz",
            ]
        )
        result["measurements"] = {
            "dino_model_load_sec": round(dino_load_sec, 4),
            "dino_inference_sec": round(dino_infer_sec, 4),
            "sam2_model_load_sec": round(sam_load_sec, 4),
            "sam2_inference_sec": round(sam_infer_sec, 4),
            "detection_count": len(detections),
            "detected_labels": [det["label"] for det in detections],
            "detection_confidences": [det["confidence"] for det in detections],
            "mask_count": len(segmentation_details),
            "mask_areas_pixels": [item["mask_area_pixels"] for item in segmentation_details],
            "cpu_only_device": "cpu",
            "peak_process_rss_mib": peak_rss_mib(),
        }
        result["memory"] = memory_samples
        result["status"] = "PASS"
        result["observed_behavior"] = (
            f"Grounding DINO Tiny on CPU detected {len(detections)} objects after deduplication "
            f"({', '.join(det['label'] for det in detections)}) in {dino_infer_sec:.2f}s; SAM 2.1 Hiera Tiny "
            f"segmented all {len(segmentation_details)} detection boxes into non-empty, aligned masks in "
            f"{sam_infer_sec:.2f}s on CPU. Models were loaded sequentially and released."
        )
    except FileNotFoundError as exc:
        result["status"] = "BLOCKED"
        result["errors"].append(str(exc))
        result["observed_behavior"] = f"BLOCKED: {exc}"
    except Exception as exc:  # noqa: BLE001
        result["status"] = "FAIL"
        result["errors"].append(f"{type(exc).__name__}: {exc}")
        result["errors"].append(traceback.format_exc()[-2000:])
        result["observed_behavior"] = f"FAIL: {type(exc).__name__}: {exc}"
    finally:
        gc.collect()
        result["runtime_sec"] = round(time.perf_counter() - start, 3)
        result["memory"].setdefault("peak_process_rss_mib", peak_rss_mib())
        write_result(OUT_DIR / "result.json", result)
        print(
            json.dumps(
                {
                    "smoke_test": result["smoke_test"],
                    "status": result["status"],
                    "runtime_sec": result["runtime_sec"],
                }
            )
        )
    return 0 if result["status"] == "PASS" else (2 if result["status"] == "BLOCKED" else 1)


if __name__ == "__main__":
    raise SystemExit(main())
