"""重训第 5 组，或依次运行全部九组实验。"""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run(script, *args):
    subprocess.run([sys.executable, str(ROOT / script), *map(str, args)], cwd=ROOT, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="执行全套实验，包含切片和测试")
    args = parser.parse_args()
    run("prepare_dataset.py")
    if args.all:
        run("experiments/pretrained.py")
        run("experiments/evaluate.py", "tiles")
        run("experiments/compare.py")
        run("experiments/thresholds_val.py")
    else:
        if (ROOT / "experiments/runs/05/done").exists():
            sys.exit("第 5 组已完成。请使用新的工作副本重复训练。")
        run("experiments/pretrained.py", "--model", "yolo11s.pt")
        run(
            "experiments/train_one.py",
            "05",
            ROOT / "experiments/weights/yolo11s.pt",
            1280,
            1,
            ROOT / "data_v2.yaml",
        )
