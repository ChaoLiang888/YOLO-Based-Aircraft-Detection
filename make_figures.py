"""根据已有实验记录和最终测试结果绘图，不启动训练。"""

from pathlib import Path
import os, json, csv

R = Path(__file__).resolve().parent
E = R / "benchmarks"
F = R / "final_results"
C = F / "charts"
C.mkdir(exist_ok=True)
os.environ.update(MPLBACKEND="Agg", MPLCONFIGDIR=str(R / "experiments/config"))
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.patches import FancyBboxPatch
import numpy as np


def rows(p):
    with p.open(encoding="utf-8-sig") as f:
        return list(csv.reader(f))[1:]


def load(p):
    return json.loads(p.read_text(encoding="utf8"))


m = load(F / "metrics.json")
v = [load(E / f"val{i}.json") for i in range(1, 10)]
t = np.array(rows(E / "thresholds_val.csv"), float).reshape(6, 19, 10)
d = rows(F / "by_image.csv")
pr = np.load(F / "pr.npz")
navy = "#163552"
blue = "#356DC4"
teal = "#008779"
orange = "#C25725"
gray = "#536D81"
palette = [gray, blue, "#8251A9", "#CE8E21", teal, orange]
mpl.rcParams.update(
    {
        "font.family": os.environ.get(
            "CHART_FONT", "Microsoft YaHei" if os.name == "nt" else "Noto Sans CJK SC"
        ),
        "font.size": 11,
        "axes.unicode_minus": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#C6D3DF",
        "axes.labelcolor": navy,
        "text.color": navy,
        "xtick.color": gray,
        "ytick.color": gray,
        "legend.frameon": False,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
    }
)
gallery = []


def chart(title, note, n=1, height=5.6):
    fig, ax = plt.subplots(1, n, figsize=(11.4, height), squeeze=False)
    fig.subplots_adjust(top=0.79, left=0.09, right=0.96, bottom=0.15, wspace=0.25)
    fig.text(0.055, 0.925, title, fontsize=19, weight="bold", va="center")
    fig.text(0.055, 0.85, note, fontsize=10.5, color=gray)
    fig.text(0.951, 0.925, f"FIG. {len(gallery)+1:02}", ha="right", color=teal, weight="bold")
    for a in ax[0]:
        a.grid(axis="y", color="#DEE7EF", linewidth=0.7)
        a.set_axisbelow(True)
    name = f"{len(gallery)+1:02}"
    gallery.append((name, title))
    return ax[0][0] if n == 1 else ax[0]


def save():
    for ext in ["png", "svg"]:
        plt.savefig(C / (gallery[-1][0] + "." + ext), dpi=240)
    plt.close()


def bars(a, labels, values, names, digits=1, colors=(teal, blue)):
    x = np.arange(len(labels))
    w = 0.76 / len(values)
    for j, (y, name) in enumerate(zip(values, names)):
        b = a.bar(x + w * (j - (len(values) - 1) / 2), y, w * 0.93, color=colors[j], label=name)
        a.bar_label(b, fmt=f"%.{digits}f", fontsize=9, padding=3)
    a.set_xticks(x, labels)
    a.set_ylim(0, max(map(max, values)) * 1.23)
    if len(names) > 1:
        a.legend(loc="upper center", ncols=len(names))


def values(key, ids=range(6)):
    return [v[i][key] * 100 for i in ids]


lab = ["v8n / 640", "11n / 640", "11n / 1024", "11s / 1024", "11s / 1280", "26s / 1024"]
ticks = [s.replace(" / ", "\n") for s in lab]
a = chart(
    "飞机检测与验证流程",
    "单类别检测   /   图像路径与标注路径分离，推理阶段仅读取图像和权重",
    height=4.4,
)
a.axis("off")
for i, (title, sub) in enumerate(
    [
        ("卫星影像", "读取原图"),
        ("预处理", "缩放至 1280"),
        ("YOLO11s", "预测候选框"),
        ("筛选与去重", "NMS 0.55\n置信度 ≥ 0.45"),
        ("检测输出", "坐标与置信度\n逐图计数"),
    ]
):
    x = i * 0.205
    a.add_patch(
        FancyBboxPatch(
            (x + 0.005, 0.42),
            0.155,
            0.39,
            boxstyle="round,pad=.009",
            facecolor=teal if i == 2 else navy,
            edgecolor="none",
        )
    )
    a.text(x + 0.082, 0.69, title, ha="center", color="white", weight="bold", fontsize=12)
    a.text(x + 0.082, 0.535, sub, ha="center", va="center", color="white", fontsize=10)
    if i < 4:
        a.annotate(
            "",
            (x + 0.201, 0.605),
            (x + 0.166, 0.605),
            arrowprops=dict(arrowstyle="->", color=gray),
        )
a.text(
    0.49,
    0.16,
    "离线评估    /    保留低分候选计算 AP，工作阈值下逐框匹配人工标注，统计识别与计数误差",
    ha="center",
    color=teal,
    fontsize=12,
)
save()
a, b = chart(
    "数据集划分与人工标注", "103 张原始影像   /   3,298 个飞机框   /   所有切片沿用原图集合", 2
)
splits = ["train", "val", "test"]
sets = [list((R / "dataset_v2/labels" / s).glob("*.txt")) for s in splits]
for ax, ys, unit in [
    (a, list(map(len, sets)), "图片数（张）"),
    (b, [sum(len(p.read_text().splitlines()) for p in fs) for fs in sets], "人工标注数（架）"),
]:
    bars(ax, ["训练集", "验证集", "测试集"], [ys], [""], 0)
    ax.set_ylabel(unit)
save()
for title, keys, names, note in [
    (
        "整图模型的精确率与召回率",
        ["P", "R"],
        ["精确率", "召回率"],
        "置信度 0.25，匹配 IoU ≥ 0.50",
    ),
    (
        "整图模型的定位精度",
        ["AP50", "AP"],
        ["AP50", "AP50–95"],
        "使用完整置信度序列，按框重叠程度评价定位质量",
    ),
]:
    a = chart(title, "验证集   /   10 张图，209 架飞机   /   " + note)
    bars(a, ticks, [values(k) for k in keys], names, 2)
    a.set_ylabel("百分比（%）")
    save()
a, b = chart(
    "第 5 组训练损失与验证损失", "YOLO11s   /   输入 1280   /   89 轮   /   逐轮原始值", 2
)
loss = np.genfromtxt(E / "runs/05/results.csv", delimiter=",", skip_header=1)
for ax, key, col in [(a, "边界框损失", 2), (b, "分类损失", 3)]:
    ax.plot(loss[:, 0], loss[:, col], color=teal, label="训练集")
    ax.plot(loss[:, 0], loss[:, col + 7], color=blue, label="验证集")
    ax.set(xlabel="训练轮次", ylabel=key)
    ax.legend()
save()
a = chart(
    "置信度阈值与 F1 分数",
    "验证集   /   6 个整图模型，各 19 档   /   第 5 组在 0.40、0.45 和 0.50 取得相同最高值",
)
for i, line in enumerate(t):
    a.plot(
        line[:, 2],
        line[:, 8] * 100,
        "o-",
        ms=3,
        lw=2.8 if i == 4 else 1.4,
        color=palette[i],
        label=lab[i],
    )
a.axvline(0.45, color=gray, ls="--", lw=1)
a.set(xlabel="置信度阈值", ylabel="F1（%）", xticks=t[0, :, 2], ylim=(0, 104))
a.legend(ncols=3, loc="lower center", fontsize=9)
save()
a, b = chart(
    "输入分辨率与检测误差", "验证集   /   置信度 0.25   /   同架构比较，训练批量与轮次也有差异", 2
)
for ax, ids, sz, name in [
    (a, [1, 2], ["640", "1024"], "YOLO11n"),
    (b, [3, 4], ["1024", "1280"], "YOLO11s"),
]:
    bars(
        ax,
        sz,
        [[v[i][key] for i in ids] for key in ["FP", "FN"]],
        ["误检", "漏检"],
        0,
        (orange, blue),
    )
    ax.set(xlabel=name + " 输入尺寸", ylabel="目标数")
save()
a = chart(
    "整图、切片及融合方案对比",
    "验证集   /   YOLO11n   /   切片大小 1024，重叠率 25%   /   合并后按原图评价",
)
bars(
    a,
    ["整图 640", "切片推理", "切片训练与推理", "整图与切片融合"],
    [values(k, [1, 6, 7, 8]) for k in ("AP50", "AP")],
    ["AP50", "AP50–95"],
    2,
)
a.set_ylabel("百分比（%）")
save()
a = chart(
    "测试集逐图飞机计数",
    "YOLO11s 1280   /   人工标注 249 架，模型检测 248 架   /   T06 计数相同，但各有一次误检与漏检",
)
bars(a, [r[0] for r in d], [[int(r[i]) for r in d] for i in (2, 3)], ["人工标注", "模型检测"], 0)
a.set_ylabel("飞机数（架）")
save()
a, b = chart(
    "测试集精确率与召回率曲线",
    "匹配 IoU ≥ 0.50   /   左图为全范围，右图放大高召回区间   /   橙点为工作阈值 0.45",
    2,
)
for ax, low in [(a, 0), (b, 0.95)]:
    ax.step(pr["recall"], pr["precision"], where="post", color=teal, lw=2)
    ax.scatter(m["recall"], m["precision"], color=orange, zorder=4)
    ax.set(
        xlim=(low, 1.002), ylim=(low, 1.003 if low else 1.04), xlabel="召回率", ylabel="精确率"
    )
save()
a = chart(
    "测试集检测混淆矩阵", "置信度 0.45   /   匹配 IoU ≥ 0.50   /   目标检测不统计背景真负例"
)
a.grid(False)
a.spines["bottom"].set_visible(False)
a.imshow([[1, 0.08], [0.08, 0]], cmap="Blues", vmin=0, vmax=1.15)
a.set_xticks([0, 1], ["预测飞机", "未检出"])
a.set_yticks([0, 1], ["标注飞机", "无对应标注"])
for x, y, txt in [
    (0, 0, "正确检出  247"),
    (1, 0, "漏检  2"),
    (0, 1, "误检  1"),
    (1, 1, "不适用"),
]:
    a.text(
        x, y, txt, ha="center", va="center", color="white" if x + y == 0 else navy, fontsize=14
    )
save()
a = chart(
    "定位要求与平均精度",
    "测试集   /   置信度扫描   /   AP50 为 99.49%，AP75 为 69.09%，AP50–95 为 61.96%",
)
bars(a, [f"{i/100:.2f}" for i in range(50, 100, 5)], [pr["ap"] * 100], [""], 2)
a.set(xlabel="匹配 IoU 阈值", ylabel="AP（%）")
save()
(F / "charts.json").write_text(json.dumps(gallery, ensure_ascii=False), encoding="utf8")
