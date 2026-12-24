"""按固定种子划分手标数据。重复运行只校验已有文件、补齐缺失文件。"""

import hashlib
import random
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw_data"
LABELS = ROOT / "manual_labels"
OUT = ROOT / "dataset_v2"
SEED = 42


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").digest()


def snapshot():
    return {p: digest(p) for base in (RAW, LABELS) for p in base.rglob("*") if p.is_file()}


def convert(path):
    rows = path.read_bytes().splitlines(keepends=True)
    if not rows:
        raise ValueError(f"空标注 {path}")
    for number, row in enumerate(rows, 1):
        fields = row.split()
        if len(fields) != 5 or fields[0] != b"15":
            raise ValueError(f"类别或格式错误 {path}:{number}")
        x, y, w, h = map(float, fields[1:])
        if not (
            0 < w <= 1
            and 0 < h <= 1
            and 0 <= x <= 1
            and 0 <= y <= 1
            and min(x - w / 2, y - h / 2, 1 - x - w / 2, 1 - y - h / 2) >= -1e-6
        ):
            raise ValueError(f"坐标异常 {path}:{number}")
    return b"".join(re.sub(rb"^(\s*)15(?=\s)", rb"\g<1>0", row) for row in rows)


def main():
    before = snapshot()
    images = sorted((RAW / "images").glob("*.jpg"))
    labels = {p.stem: p for p in LABELS.glob("*.txt") if p.name != "classes.txt"}
    if not images or {p.stem for p in images} != set(labels):
        raise ValueError("图片和手动标注不匹配")
    random.Random(SEED).shuffle(images)
    n = round(len(images) / 10)
    if not n:
        raise ValueError("图片不足以划分三个集合")
    splits = {"train": images[: -2 * n], "val": images[-2 * n : -n], "test": images[-n:]}
    config = {
        "path": OUT.as_posix(),
        **{s: f"images/{s}" for s in splits},
        "nc": 1,
        "names": {0: "airplane"},
    }
    plan = {
        ROOT
        / "data_v2.yaml": yaml.safe_dump(config, allow_unicode=True, sort_keys=False).encode(
            "utf-8"
        )
    }
    for split, files in splits.items():
        for src in files:
            label = labels[src.stem]
            plan[OUT / "images" / split / src.name] = src
            plan[OUT / "labels" / split / label.name] = convert(label)

    expected = {
        p: before[v] if isinstance(v, Path) else hashlib.sha256(v).digest()
        for p, v in plan.items()
    }
    for base in (OUT / "images", OUT / "labels"):
        for p in base.rglob("*"):
            if p.is_file() and p not in plan and p.suffix.lower() != ".cache":
                raise FileExistsError(f"发现额外文件，已停止 {p}")
    for path, checksum in expected.items():
        if path.exists() and digest(path) != checksum:
            raise FileExistsError(f"已有文件内容不同，拒绝覆盖 {path}")
    for path, value in plan.items():
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                stream.write(value.read_bytes() if isinstance(value, Path) else value)
    if snapshot() != before or any(digest(p) != h for p, h in expected.items()):
        raise RuntimeError("源文件或输出文件校验失败")
    print(f"SHA-256 verified: {len(before)} originals, {len(plan)} outputs")


if __name__ == "__main__":
    main()
