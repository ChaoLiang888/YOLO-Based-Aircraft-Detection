"""卫星影像飞机检测。默认检测测试集，未整理数据时检测 extras。支持单张或文件夹。"""

from pathlib import Path
import os, argparse, csv, time, json
from datetime import datetime

ROOT = Path(__file__).resolve().parent
os.environ.update(
    YOLO_CONFIG_DIR=str(ROOT / "experiments/config"),
    YOLO_OFFLINE="true",
    YOLO_AUTOINSTALL="false",
)
import cv2
import numpy as np
import torch
from torchvision.ops import nms
from ultralytics import YOLO

WEIGHT = ROOT / "weights/05.pt"
TEST = ROOT / "dataset_v2/images/test"


def read_image(path):
    im = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise ValueError(f"无法读取图像 {path}")
    return im


def write_image(path, im):
    ok, data = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 96])
    if not ok:
        raise OSError(path)
    data.tofile(path)


def annotate(im, boxes, color=(90, 246, 69), scores=True):
    canvas = im.copy()
    width = max(2, round(min(im.shape[:2]) / 900))
    for row in boxes:
        x, y, r, b = np.rint(row[:4]).astype(int)
        cv2.rectangle(canvas, (x, y), (r, b), color, width, cv2.LINE_AA)
        if scores:
            text = f"{row[4]:.2f}"
            scale = width * 0.22
            (tw, th), _ = cv2.getTextSize(text, 0, scale, 2)
            left = max(0, min(x, im.shape[1] - tw - 6))
            top = y - th - 10 if y >= th + 10 else y
            cv2.rectangle(canvas, (left, top), (left + tw + 6, top + th + 9), color, -1)
            cv2.putText(
                canvas, text, (left + 3, top + th + 3), 0, scale, (25, 34, 33), 2, cv2.LINE_AA
            )
    return canvas


class Detector:
    def __init__(self, weights, size, device):
        self.model = YOLO(str(weights))
        if self.model.task != "detect" or self.model.names != {0: "airplane"}:
            raise ValueError("请使用单类别 airplane 检测权重")
        self.size, self.device = size, device

    def predict(self, im):
        # 与原九组实验保持一致，先保留低分候选用于 AP，再按工作阈值筛选。
        raw = self.model.predict(
            im,
            imgsz=self.size,
            device=self.device,
            conf=0.001,
            iou=0.6,
            max_det=300,
            quantize=16 if self.device != "cpu" else None,
            verbose=False,
        )[0].boxes.data[:, :5]
        keep = nms(raw[:, :4], raw[:, 4], 0.55)[:300]
        return raw[keep].cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=TEST if TEST.is_dir() else ROOT / "raw_data/extras",
        help="单张图片或图片目录",
    )
    parser.add_argument("--weights", type=Path, default=WEIGHT)
    parser.add_argument("--output", type=Path, help="新建的输出目录，默认按时间命名")
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--conf", type=float, default=0.45)
    parser.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--candidates", action="store_true", help="保留低分候选，供离线评估")
    args = parser.parse_args()
    if not 0.001 <= args.conf <= 1 or args.imgsz <= 0 or args.imgsz % 32:
        parser.error("置信度须在 0.001 至 1 之间，尺寸须为 32 的正整数倍")
    if not args.weights.is_file():
        parser.error(f"权重不存在 {args.weights}")
    source = args.source
    paths = (
        [source]
        if source.is_file()
        else sorted(
            p
            for p in source.glob("*")
            if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
        )
    )
    if not paths:
        parser.error("未找到图片")
    out = args.output or ROOT / "detections" / datetime.now().strftime("%Y%m%d_%H%M%S")
    if out.exists():
        parser.error("输出目录已存在，请指定新目录以免覆盖")
    detector = Detector(args.weights, args.imgsz, args.device)
    detector.predict(read_image(paths[0]))  # 预热不计时
    (out / "images").mkdir(parents=True)
    config = dict(vars(args), output=out, names=detector.model.names, nms_iou=0.55)
    (out / "settings.json").write_text(json.dumps(config, default=str, indent=2), encoding="utf8")
    with (out / "counts.csv").open("w", encoding="utf-8-sig", newline="") as cf, (
        out / "boxes.csv"
    ).open("w", encoding="utf-8-sig", newline="") as bf:
        counts, coords = csv.writer(cf), csv.writer(bf)
        counts.writerow(["图片", "检测数量", "推理毫秒"])
        coords.writerow(["图片", "类别", "置信度", "左", "上", "右", "下"])
        for p in paths:
            im = read_image(p)
            start = time.perf_counter()
            raw = detector.predict(im)
            ms = (time.perf_counter() - start) * 1000
            boxes = raw[raw[:, 4] >= args.conf]
            if args.candidates:
                np.save(out / (p.name + ".npy"), raw)
            write_image(out / "images" / (p.name + ".jpg"), annotate(im, boxes))
            counts.writerow([p.name, len(boxes), round(ms, 3)])
            for x, y, r, b, score in boxes:
                coords.writerow([p.name, "airplane", float(score), *map(float, (x, y, r, b))])
            print(f"{p.name}  {len(boxes)} 架  {ms:.1f} ms")
    print("结果目录", out)


if __name__ == "__main__":
    main()
