from pathlib import Path
import csv, ast, hashlib, json, math, collections
import numpy as np
from scipy.optimize import linear_sum_assignment
from PIL import Image, ImageDraw, ImageFont
import os

out = Path(__file__).resolve().parent.parent / "audit_output"
out.mkdir()
root = out.parent


def snapshot():
    return {
        p: hashlib.sha256(p.read_bytes()).digest()
        for p in (root / "raw_data").rglob("*")
        if p.is_file() and out not in p.parents
    }


before = snapshot()
refs = collections.defaultdict(list)
for r in csv.DictReader((root / "raw_data/annotations.csv").open()):
    x, y = zip(*ast.literal_eval(r["geometry"]))
    raw = (min(x), min(y), max(x), max(y))
    refs[r["image_id"]].append(
        (r["id"], r["class"], raw, tuple(max(0, min(2560, v)) for v in raw))
    )
imgs = list((root / "dataset_v2/images").glob("*/*.jpg"))
assert len(imgs) == len(refs) == 103 and set(refs) == {p.name for p in imgs}
kinds = ["疑似漏标", "疑似误标", "框差异", "未触发筛选", "官方疑似重复"]


def score(a, b):
    x, y, X, Y = a
    u, v, U, V = b
    inter = max(0, min(X, U) - max(x, u)) * max(0, min(Y, V) - max(y, v))
    return inter / ((X - x) * (Y - y) + (U - u) * (V - v) - inter)


def fmt(a):
    return " ".join(f"{z:.2f}" for z in a) if a else ""


font = ImageFont.truetype(
    os.environ.get(
        "CJK_FONT",
        (
            "msyhbd.ttc"
            if os.name == "nt"
            else "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
        ),
    ),
    17,
)


def drawcase(im, a, b, key, kind, info):
    boxes = [z for z in (a, b) if z]
    l, t, r, d = zip(*boxes)
    w = math.ceil(max(180, 1.9 * max(max(r) - min(l), max(d) - min(t))))
    x = max(0, min(2560 - w, round((max(r) + min(l) - w) / 2)))
    y = max(0, min(2560 - w, round((max(d) + min(t) - w) / 2)))
    tile = im.crop((x, y, x + w, y + w)).resize((360, 360), Image.Resampling.LANCZOS)
    pic = Image.new("RGB", (1096, 442), "#102338")
    g = ImageDraw.Draw(pic)
    g.text((8, 6), key + "    " + kind + "    " + info, font=font)
    for j, (box, title, color) in enumerate(
        [(None, "原图", "#ffffff"), (a, "手动", "#42ffae"), (b, "Airbus", "#ffc34d")]
    ):
        offset = 4 + j * 364
        pic.paste(tile, (offset, 39))
        g.text(
            (offset + 4, 408),
            title + ("  " + fmt(box) if box else ("  无匹配框" if j else "")),
            font=font,
            fill=color,
        )
        if box:
            coords = [
                min(359, max(0, round((z - [x, y][i % 2]) * 360 / w)))
                + (offset if i % 2 == 0 else 39)
                for i, z in enumerate(box)
            ]
            g.rectangle(coords, outline=color, width=3)
    pic.save(out / "crops" / (key + ".jpg"), quality=94, subsampling=0)


(out / "crops").mkdir(exist_ok=True)
rows = []
summary = []
pairs = []
for p in sorted(imgs):
    s = p.parent.name
    assert hashlib.sha256(p.read_bytes()).digest() == before[root / "raw_data/images" / p.name]
    im = Image.open(p).convert("RGB")
    assert im.size == (2560, 2560)
    name = p.stem + ".txt"
    labels = (root / "manual_labels" / name).read_text().splitlines()
    data = (root / "dataset_v2/labels" / s / name).read_text().splitlines()
    assert data == ["0" + line[2:] for line in labels]
    manual = []
    for line in labels:
        c, x, y, w, h = map(float, line.split())
        assert c == 15
        manual.append(tuple(z * 2560 for z in (x - w / 2, y - h / 2, x + w / 2, y + h / 2)))
    ref = refs[p.name]
    M = np.array([[score(a, b[-1]) for b in ref] for a in manual])
    ii, jj = linear_sum_assignment(np.where(M >= 0.2, 1000 + M, 0), maximize=True)
    match = {i: j for i, j in zip(ii, jj) if M[i, j] >= 0.2}
    counts = [0] * 5
    for i, j in (
        list(match.items())
        + [(i, None) for i in range(len(manual)) if i not in match]
        + [(None, j) for j in range(len(ref)) if j not in match.values()]
    ):
        a = manual[i] if i is not None else None
        rid, cat, raw, b = ref[j] if j is not None else ("", "", None, None)
        line = i + 1 if a else ""
        ov = dist = ratio = best = ""
        reason = ""
        if a and b:
            ov = M[i, j]
            dist = math.hypot(a[0] + a[2] - b[0] - b[2], a[1] + a[3] - b[1] - b[3]) / 2
            ratio = dist / math.hypot(b[2] - b[0], b[3] - b[1])
            k = 2 if ov < 0.5 or ratio > 0.20 else 3
            reason = "、".join(
                z for z, v in [("低重叠", ov < 0.5), ("中心偏移", ratio > 0.2)] if v
            )
            pairs.append(
                [
                    s,
                    p.name,
                    line,
                    rid,
                    cat,
                    round(ov, 5),
                    round(dist, 2),
                    round(ratio, 5),
                    kinds[k],
                ]
            )
        else:
            k = 1 if a else 0
            best = round((M[i, :] if a else M[:, j]).max(), 5)
        if k == 0 and best >= 0.2:
            i = int(M[:, j].argmax())
            assert i in match
            a = manual[i]
            line = i + 1
            k = 4
            reason = "同一手动框已配对官方ID " + ref[match[i]][0]
        counts[k] += 1
        if k == 3:
            continue
        key = f"D{len(rows)+1:04d}"
        info = (
            f"{s}   {p.stem[:8]}   "
            + (f"IoU {ov:.3f}   {reason}" if k == 2 else f"最高 IoU {best:.3f}")
            + "   "
            + cat
        )
        drawcase(im, a, b, key, kinds[k], info)
        rows.append(
            [
                key,
                kinds[k],
                s,
                p.name,
                line,
                rid,
                cat,
                fmt(a),
                fmt(raw),
                fmt(b),
                "是" if raw != b else "",
                round(ov, 5) if k == 2 else "",
                round(dist, 2) if k == 2 else "",
                round(ratio, 5) if k == 2 else "",
                best,
                reason,
                "crops/" + key + ".jpg",
            ]
        )
    assert sum(counts[1:4]) == len(manual) and sum(counts) - counts[1] == len(ref)
    summary.append([s, p.name, len(manual), len(ref), *counts, sum(counts[:3])])


def save(name, head, items):
    with (out / name).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(head.split())
        w.writerows(items)


save(
    "differences.csv",
    "编号 类型 集合 图片 手动行号 官方ID 官方类别 手动框 官方原框 官方可见框 官方越界 IoU 中心距离px 相对偏移 未配对最高IoU 原因 局部图",
    rows,
)
save(
    "images.csv",
    "集合 图片 手动数 官方数 疑似漏标 疑似误标 框差异 未触发筛选 官方疑似重复 待复核数",
    sorted(summary, key=lambda a: -a[-1]),
)
save("matches.csv", "集合 图片 手动行号 官方ID 官方类别 IoU 中心距离px 相对偏移 筛选结果", pairs)
for file in (out / "crops").glob("*.jpg"):
    with Image.open(file) as pic:
        pic.load()
assert len(list((out / "crops").glob("*.jpg"))) == len(rows)
assert before == snapshot()
print(
    "verified",
    len(before),
    len(rows),
    len(pairs),
    sum(x[-1] > 0 for x in summary),
    sum(t[2] != t[3] for v in refs.values() for t in v),
)
for s in ["train", "val", "test"]:
    print(s, np.sum([x[2:] for x in summary if x[0] == s], axis=0))
print(collections.Counter((r[1], r[6], r[-2]) for r in rows))
print(sorted(summary, key=lambda x: -x[-1])[:6])
