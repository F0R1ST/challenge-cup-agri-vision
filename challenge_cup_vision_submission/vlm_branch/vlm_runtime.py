from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from PIL import Image, ImageOps

MODEL_ID = "Qwen/Qwen3-VL-2B-Instruct"
PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_LOCAL_MODEL = PROJECT_ROOT / "models" / "Qwen3-VL-2B-Instruct"


def resolve_model(model: str | None) -> str:
    if model:
        candidate = Path(model).expanduser()
        return str(candidate.resolve()) if candidate.exists() else model
    if (DEFAULT_LOCAL_MODEL / "config.json").exists():
        return str(DEFAULT_LOCAL_MODEL)
    return MODEL_ID


ROI_TOP_RATIO = 0.38

SURFACES = {"lawn", "non_lawn", "mixed", "unknown"}
QUALITIES = {"good", "blurred", "overexposed", "dark", "obstructed", "unknown"}
OBJECT_TYPES = {
    "person",
    "animal",
    "vehicle",
    "rock",
    "branch",
    "planter",
    "curb",
    "hole",
    "water",
    "tree",
    "shrub",
    "sign",
    "wall",
    "road",
    "steps",
    "snow",
    "fallen_leaves",
    "other",
}
SAFETY_TYPES = OBJECT_TYPES - {"snow", "fallen_leaves"}

SURFACE_ZH = {
    "lawn": "可修剪草坪",
    "non_lawn": "非草坪地面",
    "mixed": "草坪与边界混合区域",
    "unknown": "无法判断地面类型",
}
OBJECT_ZH = {
    "person": "人员",
    "animal": "动物",
    "vehicle": "车辆",
    "rock": "石块",
    "branch": "树枝",
    "planter": "花盆",
    "curb": "路沿",
    "hole": "坑洞",
    "water": "积水",
    "tree": "树木",
    "shrub": "灌木",
    "sign": "标牌",
    "wall": "墙体",
    "road": "道路",
    "steps": "台阶",
    "snow": "积雪",
    "fallen_leaves": "落叶",
    "other": "其他物体",
}


DEFAULT_PROMPT = """你是农业机器人演示中的视觉信息提取器，不负责决定车辆是否行动。

输入包含两张同一时刻的图像：
- 图1：完整相机画面；
- 图2：图1下方的机器人前方作业区域放大图。

请完成四件事：
1. 判断图1的主要地面：lawn、non_lawn、mixed 或 unknown。
2. 无论地面类型如何，分别判断是否看见真实积雪和脱落的落叶。
3. 只选出一个最需要关注的主要物体；没有则为none。
4. 判断图像质量。不要根据屏幕、海报或文字内容猜测物体。

目标规则：
- `h`只表示最主要的一个安全关注物。积雪和落叶由sn/lv表示，不要放入h。
- 不要输出坐标或物体数组；像素定位由另一个分割模型负责。

只输出一行紧凑合法JSON，不要Markdown、换行、解释或置信度。`sn`和`lv`只能是0或1：
{"s":"lawn","sn":0,"lv":0,"q":"good","h":"rock"}

字段：s=lawn|non_lawn|mixed|unknown；q=good|blurred|overexposed|dark|obstructed|unknown；
h只能是person|animal|vehicle|rock|branch|planter|curb|hole|water|tree|shrub|sign|wall|road|steps|other|none。
"""

ADAPTIVE_PROMPT = DEFAULT_PROMPT.replace(
    "- 图2：图1下方的机器人前方作业区域放大图。",
    "- 图2：像素模型选出的疑似积雪或落叶候选区域；候选可能是白石或反光，必须独立核验。",
)


@dataclass(frozen=True)
class VLMResult:
    parsed: dict[str, Any]
    raw_response: str
    parse_ok: bool
    advisory: str
    latency_ms: float
    peak_vram_mb: float
    model: str
    warnings: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "challenge_cup_vlm_final",
            "advisory": self.advisory,
            "parse_ok": self.parse_ok,
            "result": self.parsed,
            "warnings": list(self.warnings),
            "raw_response": self.raw_response,
            "latency_ms": round(self.latency_ms, 1),
            "peak_vram_mb": round(self.peak_vram_mb, 1),
            "model": self.model,
        }


def load_rgb_image(image: str | Path | Image.Image) -> Image.Image:
    if isinstance(image, Image.Image):
        return ImageOps.exif_transpose(image).convert("RGB")
    resolved = Path(image).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"图像不存在：{resolved}")
    with Image.open(resolved) as source:
        return ImageOps.exif_transpose(source).convert("RGB")


def crop_work_roi(image: Image.Image, top_ratio: float = ROI_TOP_RATIO) -> Image.Image:
    if not 0.0 < top_ratio < 1.0:
        raise ValueError("top_ratio must be between 0 and 1")
    top = max(0, min(image.height - 1, round(image.height * top_ratio)))
    return image.crop((0, top, image.width, image.height))


def _extract_json(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("response contains no JSON object")
    value = json.loads(cleaned[start : end + 1])
    if not isinstance(value, dict):
        raise ValueError("response JSON is not an object")
    return value


def _normalise_box(value: Any) -> list[int] | None:
    if not isinstance(value, list) or len(value) != 4:
        return None
    if any(not isinstance(item, (int, float)) or isinstance(item, bool) for item in value):
        return None
    x1, y1, x2, y2 = (round(float(item)) for item in value)
    if not all(0 <= item <= 1000 for item in (x1, y1, x2, y2)):
        return None
    if x1 >= x2 or y1 >= y2:
        return None
    return [x1, y1, x2, y2]


def _make_summary(
    surface: str,
    snow: bool,
    fallen_leaves: bool,
    objects: list[dict[str, Any]],
) -> str:
    parts = [f"地面：{SURFACE_ZH[surface]}"]
    covers: list[str] = []
    if snow:
        covers.append("积雪")
    if fallen_leaves:
        covers.append("落叶")
    if covers:
        parts.append("覆盖物：" + "、".join(covers))
    hazards = []
    for item in objects:
        if item["type"] in SAFETY_TYPES:
            label = OBJECT_ZH[item["type"]]
            if label not in hazards:
                hazards.append(label)
    parts.append("关注物：" + ("、".join(hazards) if hazards else "未发现指定危险物"))
    return "；".join(parts)


def _normalise_flag(value: Any, field: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and not isinstance(value, bool) and value in {0, 1}:
        return bool(value)
    raise ValueError(f"{field} is not 0/1 or a boolean")


def _normalise(value: dict[str, Any]) -> tuple[dict[str, Any], tuple[str, ...]]:
    surface = value.get("s", value.get("surface"))
    snow = _normalise_flag(value.get("sn", value.get("snow")), "snow")
    fallen_leaves = _normalise_flag(
        value.get("lv", value.get("fallen_leaves")), "fallen_leaves"
    )
    quality = value.get("q", value.get("quality"))
    if "h" in value:
        primary_hazard = value.get("h")
        raw_objects = [] if primary_hazard == "none" else [primary_hazard]
    else:
        raw_objects = value.get("o", value.get("objects"))

    if surface not in SURFACES:
        raise ValueError(f"invalid surface: {surface!r}")
    if quality not in QUALITIES:
        raise ValueError(f"invalid quality: {quality!r}")
    if not isinstance(raw_objects, list):
        raise ValueError("objects is not a list")

    warnings: list[str] = []
    objects: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for index, item in enumerate(raw_objects[:8]):
        if isinstance(item, str):
            object_type = item
            source_image = None
            box = None
        elif isinstance(item, list) and len(item) == 6:
            object_type = item[0]
            source_image = item[1]
            box = _normalise_box(item[2:6])
        elif isinstance(item, dict):
            object_type = item.get("type")
            source_image = item.get("source_image")
            box = _normalise_box(item.get("bbox_2d"))
        else:
            warnings.append(f"objects[{index}] ignored: invalid shape")
            continue
        if object_type not in OBJECT_TYPES:
            warnings.append(f"objects[{index}] ignored: invalid type")
            continue
        if source_image is None and box is None:
            key = (object_type,)
            normalised_object = {"type": object_type}
        else:
            if source_image not in {1, 2}:
                warnings.append(f"objects[{index}] ignored: invalid source_image")
                continue
            if box is None:
                warnings.append(f"objects[{index}] ignored: invalid bbox_2d")
                continue
            key = (object_type, source_image, *box)
            normalised_object = {
                "type": object_type,
                "source_image": source_image,
                "bbox_2d": box,
            }
        if key in seen:
            continue
        seen.add(key)
        objects.append(normalised_object)
        if len(objects) == 4:
            break

    # Deterministic consistency repair: structured detections override a forgotten boolean.
    snow = bool(snow or any(item["type"] == "snow" for item in objects))
    fallen_leaves = bool(
        fallen_leaves or any(item["type"] == "fallen_leaves" for item in objects)
    )
    safety_objects = [item for item in objects if item["type"] in SAFETY_TYPES]
    if safety_objects or snow or fallen_leaves:
        advisory = "ALERT"
    elif surface == "lawn" and quality == "good":
        advisory = "CLEAR"
    else:
        advisory = "REVIEW"

    normalised = {
        "surface": surface,
        "snow": snow,
        "fallen_leaves": fallen_leaves,
        "quality": quality,
        "objects": objects,
        "summary": _make_summary(surface, snow, fallen_leaves, objects),
        "advisory": advisory,
        "control_authority": False,
    }
    return normalised, tuple(warnings)


class AgricultureVLM:
    def __init__(
        self,
        model: str | None = None,
        *,
        max_visual_tokens: int = 512,
        min_visual_tokens: int = 128,
        max_new_tokens: int = 48,
    ) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError("未检测到 CUDA。请先运行 check_setup.py。")

        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.model_name = resolve_model(model)
        self.max_new_tokens = max_new_tokens
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

        print(f"正在加载 VLM 模型：{self.model_name}")
        print(
            f"推理精度：{dtype}；单图视觉 token：{min_visual_tokens}-{max_visual_tokens}；"
            f"最多生成：{max_new_tokens} token"
        )
        self.processor = AutoProcessor.from_pretrained(self.model_name)
        self.processor.image_processor.size = {
            "longest_edge": max_visual_tokens * 32 * 32,
            "shortest_edge": min_visual_tokens * 32 * 32,
        }
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.model_name,
            dtype=dtype,
            device_map="auto",
            low_cpu_mem_usage=True,
        )
        self.model.eval()
        print("VLM 模型加载完成。")

    @torch.inference_mode()
    def analyse_images(
        self,
        full_image: str | Path | Image.Image,
        roi_image: str | Path | Image.Image | None = None,
        *,
        prompt: str = DEFAULT_PROMPT,
        detail_context: str = "机器人前方作业区域放大图",
    ) -> VLMResult:
        full = load_rgb_image(full_image)
        roi = load_rgb_image(roi_image) if roi_image is not None else crop_work_roi(full)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "图1（完整画面）："},
                    {"type": "image", "image": full},
                    {"type": "text", "text": f"图2（{detail_context}）："},
                    {"type": "image", "image": roi},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.model.device)

        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        started = time.perf_counter()
        generated_ids = self.model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
        )
        torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - started) * 1000.0
        peak_vram_mb = torch.cuda.max_memory_allocated() / 1024**2

        trimmed = [
            output[len(input_ids) :]
            for input_ids, output in zip(inputs.input_ids, generated_ids)
        ]
        raw = self.processor.batch_decode(
            trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0].strip()

        try:
            parsed, warnings = _normalise(_extract_json(raw))
            parse_ok = True
            advisory = str(parsed["advisory"])
        except (ValueError, json.JSONDecodeError) as exc:
            parsed = {
                "error": str(exc),
                "summary": "模型输出无法解析，请人工复核",
                "advisory": "REVIEW",
                "control_authority": False,
            }
            warnings = ()
            parse_ok = False
            advisory = "REVIEW"

        return VLMResult(
            parsed=parsed,
            raw_response=raw,
            parse_ok=parse_ok,
            advisory=advisory,
            latency_ms=latency_ms,
            peak_vram_mb=peak_vram_mb,
            model=self.model_name,
            warnings=warnings,
        )

    def analyse(self, image: str | Path | Image.Image) -> VLMResult:
        return self.analyse_images(image)

    def prewarm(self) -> VLMResult:
        dummy = Image.new("RGB", (640, 480), (64, 96, 64))
        return self.analyse_images(dummy)


__all__ = [
    "AgricultureVLM",
    "ADAPTIVE_PROMPT",
    "DEFAULT_PROMPT",
    "VLMResult",
    "OBJECT_ZH",
    "ROI_TOP_RATIO",
    "crop_work_roi",
]
