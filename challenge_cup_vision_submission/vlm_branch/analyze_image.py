from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from render import make_offline_report
from segmentation_runtime import DEFAULT_CHECKPOINT, SegmentationRuntime, select_detail_roi
from vlm_runtime import (
    AgricultureVLM,
    ADAPTIVE_PROMPT,
    DEFAULT_PROMPT,
    ROI_TOP_RATIO,
    load_rgb_image,
)


PROJECT_ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="VLM最终支路：整图+前方ROI语义分析。")
    parser.add_argument("image", type=Path)
    parser.add_argument("--model", help="本地模型目录或模型 ID")
    parser.add_argument("--max-visual-tokens", type=int, default=512)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--prewarm", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--segmentation", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--adaptive-roi", action=argparse.BooleanOptionalAction, default=False)
    return parser.parse_args()


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    args = parse_args()
    image_path = args.image.resolve()
    source = load_rgb_image(image_path)
    display_image = source
    detail_image: Image.Image | None = None
    detail_context = "机器人前方作业区域放大图"
    analysis_prompt = DEFAULT_PROMPT
    segmentation_payload: dict[str, object] | None = None
    if args.segmentation:
        segmentation = SegmentationRuntime(args.checkpoint)
        segmentation.prewarm()
        segmentation_result = segmentation.predict(
            cv2.cvtColor(np.asarray(source), cv2.COLOR_RGB2BGR)
        )
        if args.adaptive_roi:
            detail_bgr, detail_selection = select_detail_roi(
                cv2.cvtColor(np.asarray(source), cv2.COLOR_RGB2BGR), segmentation_result
            )
            detail_image = Image.fromarray(cv2.cvtColor(detail_bgr, cv2.COLOR_BGR2RGB))
            if detail_selection["strategy"] == "segmentation_cover_component":
                detail_context = (
                    "像素模型选出的疑似积雪或落叶候选区域；候选可能是白石或反光，请独立核验"
                )
                analysis_prompt = ADAPTIVE_PROMPT
        else:
            detail_selection = {
                "strategy": "robot_front_fallback",
                "bbox_xyxy": [
                    0,
                    round(source.height * ROI_TOP_RATIO),
                    source.width,
                    source.height,
                ],
                "dominant_cover": None,
            }
        segmentation_payload = {
            **segmentation_result.as_dict(),
            "detail_selection": detail_selection,
        }
        display_image = Image.fromarray(
            cv2.cvtColor(segmentation_result.overlay_bgr, cv2.COLOR_BGR2RGB)
        )

    model = AgricultureVLM(
        model=args.model,
        max_visual_tokens=args.max_visual_tokens,
        max_new_tokens=args.max_new_tokens,
    )
    if args.prewarm:
        print("正在预热模型……")
        model.prewarm()
    result = model.analyse_images(
        source,
        detail_image,
        prompt=analysis_prompt,
        detail_context=detail_context,
    )
    payload = {"image": str(image_path), **result.as_dict()}
    if segmentation_payload is not None:
        payload["segmentation"] = segmentation_payload
        has_pixel_cover = (
            float(segmentation_payload["snow_ratio"]) >= 0.001
            or float(segmentation_payload["fallen_leaves_ratio"]) >= 0.001
        )
        payload["system_advisory"] = "ALERT" if has_pixel_cover else result.advisory
    else:
        payload["system_advisory"] = result.advisory

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = (args.output_dir or PROJECT_ROOT / "outputs" / "analysis" / stamp).resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    json_path = output_dir / f"{image_path.stem}.json"
    preview_path = output_dir / f"{image_path.stem}_demo.jpg"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    preview = make_offline_report(source, result.parsed, payload, display_image=display_image)
    preview.save(preview_path, quality=92)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    print(f"结果：{json_path}")
    print(f"预览：{preview_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
