from __future__ import annotations

import argparse
import sys
from pathlib import Path

from modelscope import snapshot_download


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="从 ModelScope 下载 Qwen3-VL 模型。")
    parser.add_argument(
        "--model",
        default="Qwen/Qwen3-VL-2B-Instruct",
        help="ModelScope 模型 ID",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    downloaded = snapshot_download(args.model, local_dir=str(output))
    config = Path(downloaded) / "config.json"
    if not config.is_file():
        raise RuntimeError(f"下载完成但没有找到 config.json：{downloaded}")
    print(f"MODEL_DOWNLOAD_OK: {Path(downloaded).resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
