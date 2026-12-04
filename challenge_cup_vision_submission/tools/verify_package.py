from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "PACKAGE_MANIFEST.json"
CHECKSUMS = ROOT / "SHA256SUMS.txt"
EXCLUDED = {MANIFEST.resolve(), CHECKSUMS.resolve()}
EXPECTED_MODEL_SHA256 = (
    "35c259ab1cfeaef8aa6544ee6e4dc2adb2307409830a26b1f6e4d8859db877dd"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def package_files() -> list[Path]:
    return sorted(
        (
            path for path in ROOT.rglob("*")
            if path.is_file()
            and path.resolve() not in EXCLUDED
            and "__pycache__" not in path.parts
        ),
        key=lambda path: path.relative_to(ROOT).as_posix(),
    )


def build_manifest() -> tuple[dict[str, object], list[str]]:
    rows = []
    checksums = []
    total_bytes = 0
    for path in package_files():
        relative = path.relative_to(ROOT).as_posix()
        size = path.stat().st_size
        digest = sha256_file(path)
        total_bytes += size
        rows.append({"path": relative, "bytes": size, "sha256": digest})
        checksums.append(f"{digest}  {relative}")
    return (
        {
            "schema_version": 1,
            "package": ROOT.name,
            "files": len(rows),
            "bytes": total_bytes,
            "file_manifest": rows,
        },
        checksums,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="生成或验证挑战杯视觉提交包清单。")
    parser.add_argument("--write", action="store_true", help="重新生成清单文件")
    args = parser.parse_args()
    manifest, checksums = build_manifest()
    model_row = next(
        row for row in manifest["file_manifest"]
        if row["path"] == "final_model/checkpoint/epoch29_best.pt"
    )
    if model_row["sha256"] != EXPECTED_MODEL_SHA256:
        raise RuntimeError("最终模型 SHA-256 与已验收版本不一致。")

    if args.write:
        MANIFEST.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        CHECKSUMS.write_text("\n".join(checksums) + "\n", encoding="utf-8")
        print(f"MANIFEST_WRITTEN files={manifest['files']} bytes={manifest['bytes']}")
        return 0

    if not MANIFEST.is_file() or not CHECKSUMS.is_file():
        raise FileNotFoundError("缺少清单；请先运行 verify_package.py --write。")
    stored = json.loads(MANIFEST.read_text(encoding="utf-8"))
    stored_checksums = CHECKSUMS.read_text(encoding="utf-8").splitlines()
    if stored != manifest or stored_checksums != checksums:
        raise RuntimeError("提交包内容与 PACKAGE_MANIFEST.json 不一致。")
    print(
        f"PACKAGE_OK files={manifest['files']} bytes={manifest['bytes']} "
        f"model_sha256={model_row['sha256']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
