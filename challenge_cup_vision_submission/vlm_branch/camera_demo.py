from __future__ import annotations

import argparse
import json
import queue
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

from render import load_font
from segmentation_runtime import (
    DEFAULT_CHECKPOINT,
    SegmentationResult,
    SegmentationRuntime,
    select_detail_roi,
)
from vlm_runtime import (
    AgricultureVLM,
    ADAPTIVE_PROMPT,
    DEFAULT_PROMPT,
    VLMResult,
    ROI_TOP_RATIO,
)


PROJECT_ROOT = Path(__file__).resolve().parent
WINDOW_NAME = "Agriculture Robot Vision Demo"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="异步农业机器人视觉 Demo：实时分割 + 低频 VLM。")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--model", help="VLM本地目录或模型ID")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--max-visual-tokens", type=int, default=512)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--auto-seconds", type=float, default=5.0)
    parser.add_argument("--segmentation", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--prewarm", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--adaptive-roi", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--run-seconds", type=float, default=0.0, help="大于0时用于限时烟测")
    return parser.parse_args()


def open_camera(index: int, width: int, height: int) -> cv2.VideoCapture:
    capture = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not capture.isOpened():
        capture.release()
        capture = cv2.VideoCapture(index)
    if not capture.isOpened():
        raise RuntimeError(f"无法打开摄像头 {index}，请尝试 --camera 1 或检查相机权限。")
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return capture


def put_latest(target: queue.Queue[Any], value: Any) -> None:
    try:
        target.put_nowait(value)
        return
    except queue.Full:
        pass
    try:
        target.get_nowait()
    except queue.Empty:
        pass
    target.put_nowait(value)


@dataclass(frozen=True)
class SegmentationPacket:
    frame_id: int
    result: SegmentationResult
    completed_at: float


@dataclass(frozen=True)
class VLMPacket:
    frame_id: int
    result: VLMResult
    snapshot_bgr: np.ndarray
    image_path: Path
    completed_at: float


class SegmentationWorker(threading.Thread):
    def __init__(self, checkpoint: Path, enabled: bool, stop_event: threading.Event) -> None:
        super().__init__(name="segmentation-worker", daemon=True)
        self.checkpoint = checkpoint
        self.enabled = enabled
        self.stop_event = stop_event
        self.input: queue.Queue[tuple[int, np.ndarray]] = queue.Queue(maxsize=1)
        self.output: queue.Queue[SegmentationPacket] = queue.Queue(maxsize=1)
        self.ready_event = threading.Event()
        self.status = "DISABLED" if not enabled else "LOADING"
        self.error: str | None = None

    def submit(self, frame_id: int, frame: np.ndarray) -> None:
        if self.status == "READY":
            put_latest(self.input, (frame_id, frame.copy()))

    def run(self) -> None:
        if not self.enabled:
            self.ready_event.set()
            return
        try:
            runtime = SegmentationRuntime(self.checkpoint)
            runtime.prewarm()
            self.status = "READY"
            self.ready_event.set()
            while not self.stop_event.is_set():
                try:
                    frame_id, frame = self.input.get(timeout=0.1)
                except queue.Empty:
                    continue
                result = runtime.predict(frame)
                put_latest(
                    self.output,
                    SegmentationPacket(frame_id, result, time.monotonic()),
                )
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            self.status = "ERROR"
            self.ready_event.set()


class VLMWorker(threading.Thread):
    def __init__(
        self,
        *,
        model: str | None,
        max_visual_tokens: int,
        max_new_tokens: int,
        prewarm: bool,
        wait_for: threading.Event,
        stop_event: threading.Event,
        output_dir: Path,
    ) -> None:
        super().__init__(name="vlm-worker", daemon=True)
        self.model_name = model
        self.max_visual_tokens = max_visual_tokens
        self.max_new_tokens = max_new_tokens
        self.should_prewarm = prewarm
        self.wait_for = wait_for
        self.stop_event = stop_event
        self.output_dir = output_dir
        self.input: queue.Queue[
            tuple[int, np.ndarray, np.ndarray | None, dict[str, object] | None]
        ] = queue.Queue(maxsize=1)
        self.output: queue.Queue[VLMPacket] = queue.Queue(maxsize=1)
        self.status = "WAITING"
        self.busy = False
        self.error: str | None = None

    def submit(
        self,
        frame_id: int,
        frame: np.ndarray,
        detail_roi: np.ndarray | None,
        detail_selection: dict[str, object] | None,
    ) -> bool:
        if self.status != "READY" or self.busy:
            return False
        put_latest(
            self.input,
            (
                frame_id,
                frame.copy(),
                detail_roi.copy() if detail_roi is not None else None,
                detail_selection,
            ),
        )
        return True

    def run(self) -> None:
        try:
            while not self.stop_event.is_set() and not self.wait_for.wait(timeout=0.1):
                pass
            if self.stop_event.is_set():
                return
            self.status = "LOADING"
            runtime = AgricultureVLM(
                model=self.model_name,
                max_visual_tokens=self.max_visual_tokens,
                max_new_tokens=self.max_new_tokens,
            )
            if self.should_prewarm:
                self.status = "PREWARM"
                runtime.prewarm()
            self.status = "READY"
            while not self.stop_event.is_set():
                try:
                    frame_id, snapshot, detail_roi, detail_selection = self.input.get(timeout=0.1)
                except queue.Empty:
                    continue
                self.busy = True
                self.status = "ANALYSING"
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                image_path = self.output_dir / f"analysis_{stamp}.jpg"
                if not cv2.imwrite(str(image_path), snapshot):
                    raise RuntimeError(f"保存分析帧失败：{image_path}")
                rgb = cv2.cvtColor(snapshot, cv2.COLOR_BGR2RGB)
                detail_image = None
                if detail_roi is not None:
                    detail_image = Image.fromarray(cv2.cvtColor(detail_roi, cv2.COLOR_BGR2RGB))
                    cv2.imwrite(str(image_path.with_name(image_path.stem + "_detail.jpg")), detail_roi)
                detail_context = "机器人前方作业区域放大图"
                analysis_prompt = DEFAULT_PROMPT
                if detail_selection and detail_selection.get("strategy") == "segmentation_cover_component":
                    detail_context = (
                        "像素模型选出的疑似积雪或落叶候选区域；候选可能是白石或反光，请独立核验"
                    )
                    analysis_prompt = ADAPTIVE_PROMPT
                result = runtime.analyse_images(
                    Image.fromarray(rgb),
                    detail_image,
                    prompt=analysis_prompt,
                    detail_context=detail_context,
                )
                payload = {
                    "image": str(image_path),
                    "detail_selection": detail_selection,
                    **result.as_dict(),
                }
                image_path.with_suffix(".json").write_text(
                    json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                put_latest(
                    self.output,
                    VLMPacket(frame_id, result, snapshot, image_path, time.monotonic()),
                )
                self.busy = False
                self.status = "READY"
        except Exception as exc:
            self.busy = False
            self.error = f"{type(exc).__name__}: {exc}"
            self.status = "ERROR"


def drain_latest(source: queue.Queue[Any], current: Any) -> Any:
    while True:
        try:
            current = source.get_nowait()
        except queue.Empty:
            return current


def resize_letterbox(image: np.ndarray, width: int, height: int) -> np.ndarray:
    scale = min(width / image.shape[1], height / image.shape[0])
    resized = cv2.resize(
        image,
        (max(1, round(image.shape[1] * scale)), max(1, round(image.shape[0] * scale))),
        interpolation=cv2.INTER_AREA,
    )
    canvas = np.full((height, width, 3), (18, 26, 36), dtype=np.uint8)
    x = (width - resized.shape[1]) // 2
    y = (height - resized.shape[0]) // 2
    canvas[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
    return canvas


def wrap_text(draw: ImageDraw.ImageDraw, text: str, font: Any, max_width: int) -> list[str]:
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
    return lines or [""]


def compose_ui(
    live_bgr: np.ndarray,
    segmentation: SegmentationPacket | None,
    vlm: VLMPacket | None,
    *,
    segmentation_status: str,
    vlm_status: str,
    auto_enabled: bool,
) -> np.ndarray:
    canvas_width, canvas_height = 1440, 800
    live_width, live_height = 960, 720
    panel_width = canvas_width - live_width
    base = live_bgr
    if segmentation is not None and time.monotonic() - segmentation.completed_at < 2.0:
        base = segmentation.result.overlay_bgr
    canvas = np.full((canvas_height, canvas_width, 3), (18, 26, 36), dtype=np.uint8)
    canvas[:live_height, :live_width] = resize_letterbox(base, live_width, live_height)

    pil = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil, "RGBA")
    title_font = load_font(28, bold=True)
    body_font = load_font(21)
    small_font = load_font(17)
    x = live_width + 25
    draw.text((x, 20), "农业机器人视觉 Demo 2.0", font=title_font, fill=(238, 244, 250, 255))

    if vlm is None:
        snapshot = resize_letterbox(live_bgr, panel_width - 50, 245)
        parsed: dict[str, Any] = {}
        advisory = "WAIT"
        latency = None
    else:
        snapshot = resize_letterbox(vlm.snapshot_bgr, panel_width - 50, 245)
        parsed = vlm.result.parsed
        advisory = vlm.result.advisory
        latency = vlm.result.latency_ms
    pixel_alerts: list[str] = []
    if segmentation is not None:
        if segmentation.result.snow_ratio >= 0.001:
            pixel_alerts.append("积雪")
        if segmentation.result.fallen_leaves_ratio >= 0.001:
            pixel_alerts.append("落叶")
    if pixel_alerts:
        advisory = "ALERT"
    snapshot_rgb = cv2.cvtColor(snapshot, cv2.COLOR_BGR2RGB)
    pil.paste(Image.fromarray(snapshot_rgb), (x, 70))
    draw = ImageDraw.Draw(pil, "RGBA")

    colors = {
        "CLEAR": (45, 205, 120, 255),
        "ALERT": (255, 90, 70, 255),
        "REVIEW": (255, 190, 65, 255),
        "WAIT": (90, 125, 160, 255),
    }
    pill_color = colors.get(advisory, colors["WAIT"])
    draw.rounded_rectangle((x, 330, x + 190, 380), radius=10, fill=pill_color)
    draw.text((x + 16, 338), advisory, font=title_font, fill=(12, 18, 24, 255))

    y = 400
    summary = str(parsed.get("summary", "等待第一次语义分析……"))
    for line in wrap_text(draw, summary, body_font, panel_width - 50):
        draw.text((x, y), line, font=body_font, fill=(225, 233, 240, 255))
        y += 31
    if pixel_alerts:
        pixel_text = "像素模型提醒：" + "、".join(pixel_alerts)
        for line in wrap_text(draw, pixel_text, body_font, panel_width - 50):
            draw.text((x, y), line, font=body_font, fill=(255, 180, 85, 255))
            y += 31
    if latency is not None:
        draw.text((x, y + 6), f"VLM：{latency:.0f} ms", font=body_font, fill=(180, 205, 225, 255))
        y += 38
    if segmentation is not None:
        seg = segmentation.result
        draw.text(
            (x, y + 6),
            f"分割：{seg.latency_ms:.0f} ms｜草坪 {seg.mowable_ratio * 100:.1f}%",
            font=body_font,
            fill=(180, 205, 225, 255),
        )
        y += 38
        draw.text(
            (x, y + 6),
            f"雪 {seg.snow_ratio * 100:.2f}%｜落叶 {seg.fallen_leaves_ratio * 100:.2f}%",
            font=body_font,
            fill=(180, 205, 225, 255),
        )

    roi_y = round(live_height * ROI_TOP_RATIO)
    draw.line((0, roi_y, live_width, roi_y), fill=(60, 220, 255, 220), width=2)
    draw.text((12, roi_y + 7), "机器人前方 VLM 放大区域", font=small_font, fill=(60, 220, 255, 255))
    draw.rectangle((20, 675, 42, 697), fill=(70, 210, 80, 220))
    draw.text((50, 673), "安全草坪掩膜", font=small_font, fill=(230, 238, 245, 255))
    draw.rectangle((215, 675, 237, 697), fill=(255, 200, 70, 220))
    draw.text((245, 673), "积雪", font=small_font, fill=(230, 238, 245, 255))
    draw.rectangle((325, 675, 347, 697), fill=(45, 145, 240, 220))
    draw.text((355, 673), "落叶", font=small_font, fill=(230, 238, 245, 255))

    status_text = (
        f"分割:{segmentation_status}｜VLM:{vlm_status}｜"
        f"自动分析:{'开' if auto_enabled else '关'}"
    )
    draw.text((20, 748), status_text, font=small_font, fill=(150, 180, 205, 255))
    draw.text(
        (690, 748),
        "空格 分析｜A 自动｜S 保存｜Q 退出",
        font=small_font,
        fill=(205, 220, 232, 255),
    )
    draw.text(
        (x, 748),
        "语义结果仅用于演示，不参与车控",
        font=small_font,
        fill=(255, 175, 100, 255),
    )
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    args = parse_args()
    output_dir = PROJECT_ROOT / "outputs" / "camera"
    output_dir.mkdir(parents=True, exist_ok=True)
    capture = open_camera(args.camera, args.width, args.height)
    stop_event = threading.Event()
    segmentation_worker = SegmentationWorker(args.checkpoint, args.segmentation, stop_event)
    vlm_worker = VLMWorker(
        model=args.model,
        max_visual_tokens=args.max_visual_tokens,
        max_new_tokens=args.max_new_tokens,
        prewarm=args.prewarm,
        wait_for=segmentation_worker.ready_event,
        stop_event=stop_event,
        output_dir=output_dir,
    )
    segmentation_worker.start()
    vlm_worker.start()

    latest_segmentation: SegmentationPacket | None = None
    latest_vlm: VLMPacket | None = None
    auto_enabled = False
    last_auto = 0.0
    last_seg_submit = 0.0
    frame_id = 0
    demo_started = time.monotonic()
    print("Demo已启动。空格分析，A切换自动分析，S保存，Q退出。")
    try:
        while True:
            if args.run_seconds > 0 and time.monotonic() - demo_started >= args.run_seconds:
                break
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError("摄像头读取失败。")
            frame_id += 1
            now = time.monotonic()
            if now - last_seg_submit >= 0.12:
                segmentation_worker.submit(frame_id, frame)
                last_seg_submit = now
            latest_segmentation = drain_latest(segmentation_worker.output, latest_segmentation)
            latest_vlm = drain_latest(vlm_worker.output, latest_vlm)

            detail_roi = None
            detail_selection = None
            if args.adaptive_roi and latest_segmentation is not None:
                detail_roi, detail_selection = select_detail_roi(frame, latest_segmentation.result)

            if auto_enabled and now - last_auto >= max(2.0, args.auto_seconds):
                if vlm_worker.submit(frame_id, frame, detail_roi, detail_selection):
                    last_auto = now

            ui = compose_ui(
                frame,
                latest_segmentation,
                latest_vlm,
                segmentation_status=segmentation_worker.status,
                vlm_status=vlm_worker.status,
                auto_enabled=auto_enabled,
            )
            cv2.imshow(WINDOW_NAME, ui)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key == 32:
                if vlm_worker.submit(frame_id, frame, detail_roi, detail_selection):
                    last_auto = now
            elif key in (ord("a"), ord("A")):
                auto_enabled = not auto_enabled
                if auto_enabled:
                    last_auto = 0.0
            elif key in (ord("s"), ord("S")):
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                path = output_dir / f"manual_{stamp}.jpg"
                if cv2.imwrite(str(path), frame):
                    print(f"画面已保存：{path}")
    finally:
        stop_event.set()
        capture.release()
        cv2.destroyAllWindows()
        segmentation_worker.join(timeout=1.0)
        vlm_worker.join(timeout=1.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
