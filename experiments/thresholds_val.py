from evaluate import E, D, read, area
import numpy as np
import json
import csv, torchvision
from ultralytics import YOLO
from ultralytics.utils import LOGGER

LOGGER.setLevel("ERROR")
rows = []
for group in range(1, 7):
    old = json.loads(
        (
            (E if (E / "val6.json").exists() else E.parent / "benchmarks") / f"val{group}.json"
        ).read_text()
    )
    weight, size, _ = old["spec"][0]
    model = YOLO(weight)
    data = []
    for p in sorted((D / "images/val").glob("*.jpg")):
        im, g = read(p)
        b = model.predict(
            im, device=0, imgsz=size, conf=0.001, iou=0.6, max_det=300, verbose=False, quantize=16
        )[0].boxes.data[:, :5]
        b = b[torchvision.ops.nms(b[:, :4], b[:, 4], 0.55)[:300]].cpu().numpy()
        inter = np.maximum(
            0, np.minimum(b[:, None, 2:4], g[:, 2:]) - np.maximum(b[:, None, :2], g[:, :2])
        ).prod(2)
        iou = inter / (area(b)[:, None] + area(g) - inter + 1e-9)
        used = set()
        ok = np.zeros(len(b), bool)
        for i, row in enumerate(iou):
            for j in np.argsort(-row):
                if row[j] < 0.5:
                    break
                if j not in used:
                    used.add(j)
                    ok[i] = True
                    break
        data.append((b[:, 4], ok, len(g)))
    group_rows = []
    for k in range(5, 96, 5):
        t = k / 100
        counts = [(int((s >= t).sum()), int(ok[s >= t].sum()), n) for s, ok, n in data]
        pred, tp, n = map(int, np.sum(counts, axis=0))
        assert n == 209
        mae = sum(abs(a - c) for a, _, c in counts) / len(counts)
        if k == 25:
            print("baseline", group, pred - tp, n - tp, old["FP"], old["FN"])
        group_rows.append(
            [
                group,
                size,
                t,
                tp,
                pred - tp,
                n - tp,
                round(tp / max(pred, 1), 6),
                round(tp / n, 6),
                round(2 * tp / (n + pred), 6),
                mae,
            ]
        )
    rows.extend(group_rows)
    print(
        "best",
        max(group_rows, key=lambda a: (a[8], -a[9], -a[5])),
        [r[2] for r in group_rows if r[8] == max(a[8] for a in group_rows)],
    )
with (E / "thresholds_val.csv").open("w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f)
    w.writerow(
        [
            "组别",
            "分辨率",
            "置信度",
            "正确检测",
            "误检",
            "漏检",
            "精确率",
            "召回率",
            "F1",
            "计数MAE",
        ]
    )
    w.writerows(rows)
