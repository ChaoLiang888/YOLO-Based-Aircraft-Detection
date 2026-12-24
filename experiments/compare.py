from train_one import E, R
import subprocess, sys, json, csv, time, io, os, traceback

sets = [
    ("yolov8n", 640, 8),
    ("yolo11n", 640, 8),
    ("yolo11n", 1024, 4),
    ("yolo11s", 1024, 2),
    ("yolo11s", 1280, 1),
    ("yolo26s", 1024, 2),
]


def path(i):
    return E / "runs" / f"{i:02}"


def read(f):
    try:
        return json.loads(f.read_text(encoding="utf8"))
    except (ValueError, OSError):
        return {}


def write(f, s, enc="utf8"):
    tmp = f.with_suffix(f.suffix + ".tmp")
    try:
        tmp.write_text(s, encoding=enc)
        tmp.replace(f)
    except PermissionError:
        pass


def result(i):
    return read(E / f"val{i}.json")


def winner(ids):
    return max(ids, key=lambda i: result(i)["AP"])


def report(state):
    scores = [result(i) for i in range(1, 10)]
    test = read(E / "test.json")
    base = winner(range(1, 7)) if all(scores[:6]) else None
    leader = winner(range(1, 10)) if all(scores) else None
    labels = [f"{n} · {s}" for n, s, b in sets] + [
        f'整图优胜组 {base or ""} 切片推理',
        f'整图优胜组 {base or ""} 切片训练',
        "整图 + 切片融合",
    ]
    headers = "组别 方案 训练轮次 Batch 峰值MiB 精确率 召回率 AP50 AP50–95 小目标召回 误检 漏检 计数MAE 毫秒/图".split()
    table = []
    interim = ""
    for i, d in enumerate(scores + [test], 1):
        prog = read(path(i) / "progress.json") if i < 10 else {}
        vals = ["—"] * 9
        if d:
            vals = [f"{d[k]:.2%}" for k in ("P", "R", "AP50", "AP", "small")] + [
                str(d["FP"]),
                str(d["FN"]),
                f"{d['MAE']:.2f}",
                f"{d['ms']:.1f}",
            ]
        if prog and not d and (path(i) / "results.csv").exists():
            lines = list(csv.DictReader((path(i) / "results.csv").read_text().splitlines()))
            if lines and lines[-1].get("metrics/mAP50-95(B)"):
                interim = f"第 {i} 组第 {lines[-1]['epoch']} 轮 · 训练器验证 AP50–95 为 {float(lines[-1]['metrics/mAP50-95(B)']):.2%}，仅供观察进度。"
        if prog and (path(i) / "done").exists():
            prog["epoch"] = int(
                (path(i) / "results.csv").read_text().splitlines()[-1].split(",")[0]
            )
        table.append(
            [
                str(i) if i < 10 else "测试",
                labels[i - 1] if i < 10 else f'验证优胜组 {leader or ""}',
                str(prog.get("epoch", "—")),
                str(prog.get("batch", "—")),
                str(prog.get("peakMiB", "—")),
            ]
            + vals
        )
    buf = io.StringIO(newline="")
    csv.writer(buf, lineterminator="\n").writerows([headers] + table)
    write(E / "comparison.csv", buf.getvalue(), "utf-8-sig")
    html = """<!doctype html><html lang="zh"><meta charset="utf-8"><meta http-equiv="refresh" content="20"><title>飞机检测实验对比</title>
 <style>body{background:#eef3f6;color:#163248;font:15px/1.7 "Microsoft YaHei",sans-serif;margin:3%}h1{margin-bottom:4px}b{color:#027664}table{border-collapse:collapse;width:100%;background:white;font-variant-numeric:tabular-nums;white-space:nowrap}th,td{padding:12px 8px;text-align:right;border-bottom:1px solid #dae3e8}td:nth-child(2){text-align:left}th{background:#163248;color:white}tr:last-child{background:#daebff}.best{background:#d6f6ed}a{color:#02665c}section{overflow:auto}p{max-width:1100px}</style>
 <h1>飞机检测实验对比</h1>83 张训练图 · 10 张验证图 · 10 张独立测试图　 <a href="comparison.csv">下载 CSV</a>"""
    html += (
        f'<p><b>{state}</b>　{time.strftime("%Y-%m-%d %H:%M:%S")}　每 20 秒刷新</p><p>{interim}</p><section><table><tr>'
        + "".join(f"<th>{h}</th>" for h in headers)
        + "</tr>"
    )
    for i, row in enumerate(table, 1):
        html += (
            ('<tr class="best">' if i == leader else "<tr>")
            + "".join(f"<td>{v}</td>" for v in row)
            + "</tr>"
        )
    html += """</table></section><p>前九行在相同的完整验证图上评估。每组以最佳权重计算，横线表示尚无结果或不适用。以验证 AP50–95 选优，最后一行只记录优胜方案的测试成绩。第 7、9 组无需额外训练。</p>
 <p>AP 按置信度从高到低匹配，取 IoU 0.50 至 0.95 的十档均值。其余检测与计数指标使用置信度 0.25、IoU 0.50。小目标按原图框面积小于 128² 像素定义，相当于 640 输入下小于 32²。MAE 为每图计数绝对误差均值。耗时包含切片和合并，不含读图与首次预热。</p>
 <p>切片为 1024 × 1024，重叠 25%，保留可见面积至少 35% 的训练框。第 9 组融合最佳整图方案和第 8 组的切片检测，合并 NMS 阈值 0.55。峰值为 PyTorch 预留显存。验证和测试样本较少，结果仅反映本次划分。</p></html>"""
    write(E / "index.html", html)


def stop():
    if (E / "STOP").exists():
        report("已停止排队")
        sys.exit()


def run(args, log, state):
    with (E / log).open("ab") as f:
        p = subprocess.Popen(
            [sys.executable, "-B", "-u", "-X", "utf8", *map(str, args)],
            stdout=f,
            stderr=subprocess.STDOUT,
        )
        while p.poll() is None:
            report(state)
            try:
                p.wait(timeout=12)
            except subprocess.TimeoutExpired:
                pass
        stop()
        if p.returncode:
            raise RuntimeError(log)


def fit(i, model, size, batch):
    stop()
    if (path(i) / "done").exists():
        return
    if path(i).exists() and not (path(i) / "weights/last.pt").exists():
        raise RuntimeError("unfinished " + str(path(i)))
    run(
        [
            E / "train_one.py",
            f"{i:02}",
            E / "weights" / (model + ".pt"),
            size,
            batch,
            E / "tiles.yaml" if i == 8 else R / "data_v2.yaml",
        ],
        f"{i:02}.log",
        f"第 {i} 组训练中 · {model} · {size}",
    )


def assess(i, spec):
    stop()
    key = "test" if i == 10 else f"val{i}"
    if (E / (key + ".json")).exists():
        return
    (E / (key + ".spec")).write_text(json.dumps(spec), encoding="utf8")
    run(
        [E / "evaluate.py", key + ".spec", "test" if i == 10 else "val"],
        key + ".log",
        "独立测试中" if i == 10 else f"第 {i} 组整图验证中",
    )


def main():
    for i, (m, s, b) in enumerate(sets, 1):
        fit(i, m, s, b)
        assess(i, [[str(path(i) / "weights/best.pt"), s, "full"]])
    best = winner(range(1, 7))
    full = result(best)["spec"]
    assess(7, [[full[0][0], 1024, "tile"]])
    m = sets[best - 1][0]
    fit(8, m, 1024, 4 if m.endswith("n") else 2)
    assess(8, [[str(path(8) / "weights/best.pt"), 1024, "tile"]])
    assess(9, full + result(8)["spec"])
    assess(10, result(winner(range(1, 10)))["spec"])
    report("全部完成")


if __name__ == "__main__":
    from filelock import FileLock

    with FileLock(str(E / "running.lock"), timeout=0):
        try:
            main()
        except Exception as exc:
            report(f"已暂停，请检查 {exc}")
            (E / "error.txt").write_text(traceback.format_exc(), encoding="utf8")
            raise
