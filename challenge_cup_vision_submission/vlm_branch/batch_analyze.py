from __future__ import annotations

import argparse
import json
import statistics
import sys
from datetime import datetime
from pathlib import Path

from vlm_runtime import AgricultureVLM


PROJECT_ROOT = Path(__file__).resolve().parent
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="批量运行VLM最终支路固定ROI语义分析。")
    parser.add_argument("directory", type=Path)
    parser.add_argument("--model")
    parser.add_argument("--max-images", type=int, default=0)
    parser.add_argument("--max-visual-tokens", type=int, default=512)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--prewarm", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    args = parse_args()
    directory = args.directory.resolve()
    images = sorted(
        path
        for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if args.max_images > 0:
        images = images[: args.max_images]
    if not images:
        raise FileNotFoundError(f"没有找到支持的图像：{directory}")

    model = AgricultureVLM(
        model=args.model,
        max_visual_tokens=args.max_visual_tokens,
        max_new_tokens=args.max_new_tokens,
    )
    warmup_ms = None
    if args.prewarm:
        warmup_ms = round(model.prewarm().latency_ms, 1)

    output_dir = PROJECT_ROOT / "outputs" / f"batch_{datetime.now():%Y%m%d_%H%M%S}"
    output_dir.mkdir(parents=True, exist_ok=False)
    results_path = output_dir / "results.jsonl"
    records: list[dict[str, object]] = []
    with results_path.open("w", encoding="utf-8") as handle:
        for index, image in enumerate(images, start=1):
            result = model.analyse(image)
            payload = {"image": str(image), **result.as_dict()}
            records.append(payload)
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
            handle.flush()
            primary = "none"
            if result.parse_ok and result.parsed.get("objects"):
                primary = str(result.parsed["objects"][0]["type"])
            print(
                f"[{index}/{len(images)}] {image.name}: "
                f"{result.advisory} | {primary} | {result.latency_ms:.0f} ms"
            )

    latencies = [float(item["latency_ms"]) for item in records]
    summary = {
        "directory": str(directory),
        "image_count": len(records),
        "prewarm_ms": warmup_ms,
        "parse_success_rate": round(sum(bool(item["parse_ok"]) for item in records) / len(records), 4),
        "advisory_counts": {
            name: sum(item["advisory"] == name for item in records)
            for name in ("CLEAR", "ALERT", "REVIEW")
        },
        "latency_ms": {
            "mean": round(statistics.fmean(latencies), 1),
            "median": round(statistics.median(latencies), 1),
        },
        "results": str(results_path),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
