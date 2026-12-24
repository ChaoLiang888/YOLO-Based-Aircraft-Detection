"""生成离线结果索引。"""

import csv, json, re
from pathlib import Path
from PIL import Image

f = Path(__file__).resolve().parent / "final_results"


def rows(name):
    with (f / name).open(encoding="utf-8-sig") as file:
        return list(csv.reader(file))[1:]


def read(name):
    return json.loads((f / name).read_text(encoding="utf8"))


m = read("metrics.json")
html = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>飞机检测 · 最终验证</title>
<style>
body{margin:0;background:#f1f5f7;color:#163552;font:16px/1.65 'Microsoft YaHei',sans-serif}header{background:#102c46;color:white;padding:32px 6%}h1{margin:0;font-size:29px}main{max-width:1280px;margin:auto;padding:20px 4%}a{color:#006f64;text-decoration:underline;text-underline-offset:4px}header a{color:#8aebd2;margin-right:22px}section{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,450px),1fr));gap:16px}article,aside{background:white;padding:18px;border-radius:8px}article img{width:100%;display:block;margin:8px auto}aside{flex:1;min-width:100px}aside b{display:block;font-size:25px;color:#006f64}div{display:flex;flex-wrap:wrap;gap:10px}table{width:100%;text-align:center;border-collapse:collapse;background:white;white-space:nowrap}th,td{padding:9px;border-bottom:1px solid #dfe9ed}th{background:#163552;color:white}tr.issue{background:#fff2df}h2{margin-top:32px}small{color:#526b7a}
</style><header><h1>飞机检测 · 最终验证</h1>
<p>YOLO11s　/　输入 1280　/　置信度 0.45　/　IoU 匹配阈值 0.50　/　10 张 Airbus 测试影像</p>
<a href="#cases">逐图结果</a><a href="#errors">错误定位</a><a href="#charts">实验图表</a><a href="by_image.csv">逐图 CSV</a><a href="boxes.csv">预测坐标</a><a href="../benchmarks/comparison.csv">原九组对比</a><a href="../benchmarks/thresholds_val.csv">阈值实验</a></header><main><div>"""
for name, key in [
    ("精确率", "precision"),
    ("召回率", "recall"),
    ("F1", "F1"),
    ("AP50", "AP50"),
    ("AP50–95", "AP50_95"),
]:
    html += f"<aside>{name}<b>{m[key]:.2%}</b></aside>"
html += f"""</div><p>人工标注 {m["gt"]} 架，检测 {m["pred"]} 架，正确匹配 {m["TP"]} 架，误检 {m["FP"]} 处，漏检 {m["FN"]} 架。小目标检出 {m["small_hits"]} / {m["small"]}，按原始框面积小于 128² 像素统计。每张计数平均绝对误差 {m["MAE"]} 架，预热后平均推理 {m["ms"]:.2f} ms，不含读写与绘图。</p>
<small>第 5 组按验证 F1 选取，阈值在测试前固定。AP 使用低分候选计算。原实验表的测试行为第 2 组，保留作历史记录。测试图虽与训练图无完全重复，但同一机场的不同影像可能跨集合出现。</small>
<h2 id="cases">逐图结果</h2><p>点击序号打开原图、人工标注、模型检测三联图。浅橙色行含错误。</p><div style="overflow:auto"><table><tr><th>序号</th><th>原图</th><th>人工</th><th>检测</th><th>正确</th><th>误检</th><th>漏检</th><th>绝对误差</th><th>耗时 ms</th><th>放大</th></tr>"""
for i, p, *nums in rows("by_image.csv"):
    cls = "issue" if int(nums[3]) + int(nums[4]) else ""
    html += (
        f'<tr class="{cls}"><td><a href="comparison/{i}.jpg">{i}</a></td><td><a href="../raw_data/images/{p}">{p[:8]}</a></td>'
        + "".join(f"<td>{a}</td>" for a in nums)
        + f'<td><a href="images/{p}.jpg">检测图</a></td></tr>'
    )
html += '</table></div><h2 id="errors">三处错误定位</h2><p>从左到右依次为原始影像、人工标注（黄）、模型检测（绿）。T06 的一次误检和一次漏检相互抵消。</p>'
for file, p, k, i, *v in rows("errors.csv"):
    note = {
        "T01_FN": "相邻小飞机，候选分数低于阈值",
        "T06_FP": "廊桥附近的地面设施被识别为飞机",
        "T06_FN": "图像边缘的截断飞机，候选分数和重叠程度均不足",
    }[file[:6]]
    html += f'<article><b>{file[:3]}　{note}</b>　候选置信度 {float(v[-2]):.3f}　IoU {float(v[-1]):.3f}<a href="errors/{file}"><img loading="lazy" src="errors/{file}" style="max-width:900px"></a></article>'
html += '<h2 id="charts">实验图表</h2><section>'
for n, title in read("charts.json"):
    html += f'<article><b>{n}　{title}</b><a href="charts/{n}.png"><img loading="lazy" src="charts/{n}.png"></a><a href="charts/{n}.png">高清 PNG</a>　<a href="charts/{n}.svg">矢量 SVG</a></article>'
html += "</section></main></html>"
for link in re.findall(r'(?:href|src)="([^"]+)"', html):
    assert link.startswith("#") or (f / link).is_file(), link
for p in f.rglob("*"):
    if p.suffix in (".jpg", ".png"):
        with Image.open(p) as im:
            im.verify()
assert len(rows("boxes.csv")) == m["pred"] and len(rows("errors.csv")) == m["FP"] + m["FN"]
(f / "index.html").write_text(html, encoding="utf8")
print("Verified image files, counts and links")
