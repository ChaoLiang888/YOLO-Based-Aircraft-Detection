"""从 detect.py 的候选框复算测试指标，并输出按图匹配结果。"""

from detect import ROOT, TEST, read_image, write_image, annotate
import os, csv, json, numpy as np, cv2, hashlib
from ultralytics.utils.metrics import ap_per_class
from PIL import Image, ImageDraw, ImageFont
import sys
from pathlib import Path

F = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "final_results"
config = json.loads((F / "settings.json").read_text())
conf = config["conf"]
assert (
    conf == 0.45
    and config["imgsz"] == 1280
    and Path(config["source"]).resolve() == TEST.resolve()
)
for folder in ("comparison", "errors"):
    (F / folder).mkdir(exist_ok=True)


def save(name, rows):
    with (F / name).open("w", encoding="utf-8-sig", newline="") as file:
        csv.writer(file).writerows(rows)


def area(a):
    return (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])


def match(b, g):
    inter = np.maximum(
        0, np.minimum(b[:, None, 2:4], g[:, 2:]) - np.maximum(b[:, None, :2], g[:, :2])
    ).prod(2)
    iou = inter / (area(b)[:, None] + area(g) - inter + 1e-9)
    idx = np.full((len(b), 10), -1, int)
    for k in range(10):
        used = set()
        for i, row in enumerate(iou):
            for j in np.argsort(-row):
                if row[j] < 0.5 + 0.05 * k:
                    break
                if j not in used:
                    used.add(j)
                    idx[i, k] = j
                    break
    return idx, iou


def compare(im, g, b, n):
    canvas = Image.new("RGB", (2424, 868), "#132c41")
    font = ImageFont.truetype(
        os.environ.get(
            "CJK_FONT",
            (
                "msyh.ttc"
                if os.name == "nt"
                else "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
            ),
        ),
        26,
    )
    for j, (label, a) in enumerate(
        [
            ("原始影像", im),
            (f"人工标注   {len(g)} 架", annotate(im, g, (0, 190, 255), False)),
            (f"模型检测   {len(b)} 架", annotate(im, b)),
        ]
    ):
        ImageDraw.Draw(canvas).text((j * 808 + 14, 9), f"T{n:02}    {label}", font=font)
        canvas.paste(
            Image.fromarray(a[:, :, ::-1]).resize((800, 800), Image.Resampling.LANCZOS),
            (j * 808 + 4, 60),
        )
    canvas.save(F / "comparison" / f"T{n:02}.jpg", quality=96, subsampling=0)


def evaluate():
    files = sorted(TEST.glob("*.jpg"))
    ms = list(csv.reader((F / "counts.csv").open(encoding="utf-8-sig")))[1:]
    assert len(files) == len(ms) == 10
    hashes = set()
    for split in ("train", "val", "test"):
        for p in (TEST.parent / split).glob("*.jpg"):
            h = hashlib.sha256(p.read_bytes()).digest()
            assert h not in hashes
            hashes.add(h)
    assert len(hashes) == 103
    ok = []
    scores = []
    details = []
    errors = []
    small = found = 0
    for n, p in enumerate(files, 1):
        im = read_image(p)
        label = ROOT / "dataset_v2/labels/test" / (p.stem + ".txt")
        assert label.read_bytes().splitlines() == [
            b"0" + x[2:] for x in (ROOT / "manual_labels" / label.name).read_bytes().splitlines()
        ]
        a = np.loadtxt(label, ndmin=2)[:, 1:] * 2560
        g = np.c_[a[:, :2] - a[:, 2:] / 2, a[:, :2] + a[:, 2:] / 2]
        b = np.load(F / (p.name + ".npy")).astype(float)
        assert (np.diff(b[:, 4]) <= 0).all()
        idx, iou = match(b, g)
        ok.append(idx >= 0)
        scores.append(b[:, 4])
        mask = b[:, 4] >= conf
        selected = b[mask]
        assert ms[n - 1][:2] == [p.name, str(len(selected))]
        targets = idx[mask, 0]
        hits = targets[targets >= 0]
        tiny = area(g) < 128**2
        small += int(tiny.sum())
        found += int(tiny[hits].sum())
        fp = np.where(targets < 0)[0]
        fn = sorted(set(range(len(g))) - set(hits))
        details.append(
            [
                f"T{n:02}",
                p.name,
                len(g),
                len(selected),
                len(hits),
                len(fp),
                len(fn),
                abs(len(g) - len(selected)),
                float(ms[n - 1][2]),
            ]
        )
        compare(im, g, selected, n)
        for kind, indices, boxes in [("FP", fp, selected), ("FN", fn, g)]:
            for i in indices:
                box = boxes[i, :4]
                x, y, r, d = box
                side = int(max(240, 2 * max(r - x, d - y)))
                u = max(0, min(2560 - side, int((x + r - side) / 2)))
                v = max(0, min(2560 - side, int((y + d - side) / 2)))

                def crop(z):
                    return cv2.resize(z[v : v + side, u : u + side], (480, 480))

                panels = [
                    crop(im),
                    crop(annotate(im, g, (0, 190, 255), False)),
                    crop(annotate(im, selected)),
                ]
                file = f"T{n:02}_{kind}_{i+1}.jpg"
                write_image(F / "errors" / file, np.hstack(panels))
                nearest = int(np.argmax(iou[:, i])) if kind == "FN" and len(b) else i
                s = float(b[nearest, 4]) if len(b) else 0
                overlap = (
                    iou[nearest, i]
                    if kind == "FN" and len(b)
                    else (iou[i].max() if kind == "FP" else 0)
                )
                errors.append(
                    [
                        file,
                        p.name,
                        kind,
                        i + 1,
                        *np.rint(box).astype(int),
                        round(s, 5),
                        round(overlap, 5),
                    ]
                )
    save(
        "by_image.csv",
        [["序号", "图片", "人工", "检测", "正确", "误检", "漏检", "绝对误差", "毫秒"]] + details,
    )
    save(
        "errors.csv",
        [["局部图", "图片", "类型", "框序号", "左", "上", "右", "下", "候选置信度", "最大IoU"]]
        + errors,
    )
    ng, pred, tp, fp, fn, ae, elapsed = np.sum([r[2:] for r in details], axis=0).tolist()
    flags = np.concatenate(ok)
    sc = np.concatenate(scores)
    ap = ap_per_class(flags, sc, np.zeros(len(sc)), np.zeros(int(ng)))[5][0]
    order = np.argsort(-sc, kind="stable")
    hit = flags[order, 0].cumsum()
    np.savez(F / "pr.npz", recall=hit / ng, precision=hit / np.arange(1, len(hit) + 1), ap=ap)
    stats = dict(
        images=len(files),
        gt=int(ng),
        pred=int(pred),
        TP=int(tp),
        FP=int(fp),
        FN=int(fn),
        precision=tp / pred,
        recall=tp / ng,
        F1=2 * tp / (ng + pred),
        AP50=ap[0],
        AP75=ap[5],
        AP50_95=ap.mean(),
        small=small,
        small_hits=found,
        MAE=ae / len(files),
        ms=elapsed / len(files),
    )
    print(stats, errors)
    (F / "metrics.json").write_text(json.dumps(stats, indent=2), encoding="utf8")


if __name__ == "__main__":
    evaluate()

