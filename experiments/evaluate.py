from train_one import E, R
import numpy as np, cv2, yaml, json, time, sys

D = R / "dataset_v2"
T = E / "tiles"


def tiles(im):
    for y in (0, 768, 1536):
        for x in (0, 768, 1536):
            yield x, y, im[y : y + 1024, x : x + 1024]


def read(p):
    im = cv2.imdecode(np.fromfile(p, np.uint8), 1)
    assert im.shape[:2] == (2560, 2560)
    a = np.loadtxt(D / "labels" / p.parent.name / (p.stem + ".txt"), ndmin=2)[:, 1:] * 2560
    return im, np.c_[a[:, :2] - a[:, 2:] / 2, a[:, :2] + a[:, 2:] / 2]


def area(b):
    return (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])


def prepare():
    for s in ("train", "val"):
        for typ in ("images", "labels"):
            (T / typ / s).mkdir(parents=True, exist_ok=True)
        for p in sorted((D / "images" / s).glob("*.jpg")):
            im, g = read(p)
            for x, y, c in tiles(im):
                stem = f"{p.stem}_{x}_{y}"
                b = np.clip(g - [x, y, x, y], 0, 1024)
                b = b[area(b) >= area(g) * 0.35]
                xy = (b[:, :2] + b[:, 2:]) / 2048
                wh = (b[:, 2:] - b[:, :2]) / 1024
                np.savetxt(
                    T / "labels" / s / (stem + ".txt"), np.c_[xy, wh], fmt="0 %.8f %.8f %.8f %.8f"
                )
                cv2.imencode(".jpg", c, [cv2.IMWRITE_JPEG_QUALITY, 97])[1].tofile(
                    T / "images" / s / (stem + ".jpg")
                )
        print(s, len(list((T / "images" / s).glob("*.jpg"))))
    (E / "tiles.yaml").write_text(
        yaml.safe_dump(
            dict(
                path=T.as_posix(), train="images/train", val="images/val", names={0: "airplane"}
            ),
            allow_unicode=True,
        ),
        encoding="utf8",
    )


def evaluate(spec, split):
    import torch, torchvision
    from ultralytics import YOLO
    from ultralytics.utils.metrics import ap_per_class

    models = {w: YOLO(w) for w, sz, mode in spec}

    def predict(im):
        parts = []
        for w, size, mode in spec:
            for x, y, c in tiles(im) if mode == "tile" else [(0, 0, im)]:
                boxes = (
                    models[w]
                    .predict(
                        c,
                        device=0,
                        imgsz=size,
                        conf=0.001,
                        iou=0.6,
                        max_det=300,
                        verbose=False,
                        quantize=16,
                    )[0]
                    .boxes.data[:, :5]
                    .clone()
                )
                boxes[:, [0, 2]] += x
                boxes[:, [1, 3]] += y
                parts.append(boxes)
        b = torch.cat(parts)
        keep = torchvision.ops.nms(b[:, :4], b[:, 4], 0.55)[:300]
        return b[keep].cpu().numpy()

    images = sorted((D / "images" / split).glob("*.jpg"))
    assert len(images) == 10
    predict(read(images[0])[0])
    times = []
    tp = []
    scores = []
    errors = []
    small = found = hits = n = pred = 0
    details = []
    for p in images:
        im, g = read(p)
        torch.cuda.synchronize()
        start = time.perf_counter()
        b = predict(im)
        times.append((time.perf_counter() - start) * 1000)
        inter = np.maximum(
            0, np.minimum(b[:, None, 2:4], g[:, 2:]) - np.maximum(b[:, None, :2], g[:, :2])
        ).prod(2)
        iou = inter / (area(b)[:, None] + area(g) - inter + 1e-9)
        ok = np.zeros((len(b), 10), bool)
        tiny = area(g) < 128**2
        small += int(tiny.sum())
        for k in range(10):
            used = set()
            for i, row in enumerate(iou):
                for j in np.argsort(-row):
                    if row[j] < 0.5 + 0.05 * k:
                        break
                    if j not in used:
                        used.add(j)
                        ok[i, k] = True
                        if not k and tiny[j] and b[i, 4] >= 0.25:
                            found += 1
                        break
        mask = b[:, 4] >= 0.25
        count = int(mask.sum())
        hit = int(ok[mask, 0].sum())
        hits += hit
        pred += count
        n += len(g)
        errors.append(abs(count - len(g)))
        tp.append(ok)
        scores.append(b[:, 4])
        details.append([p.name, len(g), count, count - hit, len(g) - hit])
    sc = np.concatenate(scores)
    ap = ap_per_class(np.concatenate(tp), sc, np.zeros(len(sc)), np.zeros(n))[5]
    return dict(
        P=hits / max(pred, 1),
        R=hits / n,
        AP50=float(ap[0, 0]),
        AP=float(ap.mean()),
        small=found / max(small, 1),
        small_n=small,
        FP=pred - hits,
        FN=n - hits,
        MAE=float(np.mean(errors)),
        ms=float(np.mean(times)),
        details=details,
        spec=spec,
    )


if __name__ == "__main__":
    if sys.argv[1] == "tiles":
        prepare()
    else:
        path = E / sys.argv[1]
        result = evaluate(json.loads(path.read_text(encoding="utf8")), sys.argv[2])
        path.with_suffix(".json").write_text(json.dumps(result))
