from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from vlm_runtime import OBJECT_ZH, ROI_TOP_RATIO


FONT_CANDIDATES = (
    Path(r"C:\Windows\Fonts\msyh.ttc"),
    Path(r"C:\Windows\Fonts\simhei.ttf"),
)


def load_font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = list(FONT_CANDIDATES)
    if bold:
        candidates.insert(0, Path(r"C:\Windows\Fonts\msyhbd.ttc"))
    for path in candidates:
        if path.is_file():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def box_on_full_image(
    box: list[int], source_image: int, width: int, height: int
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    fx1 = x1 / 1000.0
    fx2 = x2 / 1000.0
    if source_image == 2:
        fy1 = ROI_TOP_RATIO + (1.0 - ROI_TOP_RATIO) * y1 / 1000.0
        fy2 = ROI_TOP_RATIO + (1.0 - ROI_TOP_RATIO) * y2 / 1000.0
    else:
        fy1 = y1 / 1000.0
        fy2 = y2 / 1000.0
    return (
        max(0, min(width - 1, round(fx1 * width))),
        max(0, min(height - 1, round(fy1 * height))),
        max(1, min(width, round(fx2 * width))),
        max(1, min(height, round(fy2 * height))),
    )


def draw_detections(image: Image.Image, parsed: dict[str, Any]) -> Image.Image:
    output = image.convert("RGB").copy()
    draw = ImageDraw.Draw(output, "RGBA")
    font = load_font(max(18, round(output.width / 55)), bold=True)
    roi_y = round(output.height * ROI_TOP_RATIO)
    draw.line((0, roi_y, output.width, roi_y), fill=(60, 220, 255, 210), width=max(2, output.width // 500))
    draw.text((12, roi_y + 8), "机器人前方分析区域", font=font, fill=(60, 220, 255, 255))

    for item in parsed.get("objects", []):
        try:
            box = box_on_full_image(
                item["bbox_2d"], int(item["source_image"]), output.width, output.height
            )
            object_type = str(item["type"])
        except (KeyError, TypeError, ValueError):
            continue
        if object_type == "snow":
            color = (40, 190, 255, 255)
        elif object_type == "fallen_leaves":
            color = (255, 155, 30, 255)
        else:
            color = (255, 70, 70, 255)
        x1, y1, x2, y2 = box
        width = max(3, output.width // 320)
        draw.rectangle(box, outline=color, width=width)
        label = OBJECT_ZH.get(object_type, object_type)
        text_box = draw.textbbox((0, 0), label, font=font)
        text_w = text_box[2] - text_box[0]
        text_h = text_box[3] - text_box[1]
        label_y = max(0, y1 - text_h - 10)
        draw.rectangle((x1, label_y, x1 + text_w + 12, label_y + text_h + 8), fill=color)
        draw.text((x1 + 6, label_y + 2), label, font=font, fill=(20, 20, 20, 255))
    return output


def make_offline_report(
    image: Image.Image,
    parsed: dict[str, Any],
    metadata: dict[str, Any],
    *,
    display_image: Image.Image | None = None,
) -> Image.Image:
    annotated = draw_detections(display_image or image, parsed)
    target_width = 960
    scale = target_width / annotated.width
    target_height = max(1, round(annotated.height * scale))
    annotated = annotated.resize((target_width, target_height), Image.Resampling.LANCZOS)
    panel_width = 470
    canvas = Image.new("RGB", (target_width + panel_width, max(target_height, 600)), (19, 27, 37))
    canvas.paste(annotated, (0, 0))
    draw = ImageDraw.Draw(canvas)
    title_font = load_font(30, bold=True)
    body_font = load_font(22)
    small_font = load_font(18)

    advisory = str(metadata.get("system_advisory", metadata.get("advisory", "REVIEW")))
    colors = {"CLEAR": (50, 205, 120), "ALERT": (255, 90, 70), "REVIEW": (255, 190, 65)}
    color = colors.get(advisory, colors["REVIEW"])
    x = target_width + 28
    draw.text((x, 28), "农业机器人 VLM", font=title_font, fill=(235, 242, 250))
    draw.rounded_rectangle((x, 82, x + 180, 132), radius=10, fill=color)
    draw.text((x + 18, 91), advisory, font=title_font, fill=(15, 20, 25))

    lines = [
        parsed.get("summary", "结果不可用"),
        f"图像质量：{parsed.get('quality', 'unknown')}",
        f"推理耗时：{metadata.get('latency_ms', 0):.0f} ms",
    ]
    segmentation = metadata.get("segmentation")
    if isinstance(segmentation, dict):
        lines.extend(
            [
                f"分割耗时：{segmentation.get('latency_ms', 0):.0f} ms",
                (
                    "掩膜占比：草坪 "
                    f"{100 * float(segmentation.get('mowable_ratio', 0)):.1f}% / "
                    f"雪 {100 * float(segmentation.get('snow_ratio', 0)):.1f}% / "
                    f"落叶 {100 * float(segmentation.get('fallen_leaves_ratio', 0)):.1f}%"
                ),
            ]
        )
    lines.append("VLM只做语义展示，不参与车控")
    y = 165
    for line in lines:
        wrapped = _wrap_text(str(line), body_font, panel_width - 56)
        for segment in wrapped:
            draw.text((x, y), segment, font=body_font, fill=(215, 225, 235))
            y += 34
        y += 10

    draw.text((x, canvas.height - 46), "VLM语义旁路｜control_authority=false", font=small_font, fill=(130, 155, 180))
    return canvas


def _wrap_text(text: str, font: ImageFont.ImageFont, max_width: int) -> list[str]:
    if not text:
        return [""]
    draw = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    lines: list[str] = []
    current = ""
    for char in text:
        candidate = current + char
        box = draw.textbbox((0, 0), candidate, font=font)
        if current and box[2] - box[0] > max_width:
            lines.append(current)
            current = char
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines


__all__ = ["box_on_full_image", "draw_detections", "load_font", "make_offline_report"]
