"""按需获取训练初始化权重。推理不调用网络。"""

import hashlib
from pathlib import Path
from urllib.request import urlopen
import argparse

SHA256 = {
    "yolo11n.pt": "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1",
    "yolo11s.pt": "85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5",
    "yolo26s.pt": "646f8bc3fe0a656803d95c294f7852321748cb29d13466a1af8862e2db384a1b",
    "yolov8n.pt": "f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36",
}


def fetch(name):
    dest = Path(__file__).resolve().parent / "weights" / name
    dest.parent.mkdir(exist_ok=True)
    if dest.exists():
        data = dest.read_bytes()
    else:
        with urlopen(
            "https://github.com/ultralytics/assets/releases/download/v8.4.0/" + name, timeout=120
        ) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != SHA256[name]:
        raise ValueError(f"权重校验失败 {name}")
    if not dest.exists():
        with dest.open("xb") as f:
            f.write(data)
    print("Verified", name)
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=list(SHA256))
    args = parser.parse_args()
    for name in [args.model] if args.model else SHA256:
        fetch(name)
