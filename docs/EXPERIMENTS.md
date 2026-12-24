# 实验复现指南

## 数据版本

本项目使用 Airbus Aircrafts Detection Sample Dataset 的 103 张有标注图。先在 LabelImg 中手工绘制 3,258 个飞机框，再用官方 CSV 辅助检查。修订 33 个 TXT 后共有 3,298 个目标。原标注在 annotation_audit/original，修订后的标注在 manual_labels。原图与官方文件均在 raw_data。仅在训练副本中将类别 15 转为 0。

- [历史复核页面](../annotation_audit/index.html) 对应修订前的数据。初筛 299 条记录，单列 183 条疑似重复后剩余 116 条复核线索。单侧标注不代表错误。
- [修订前后对照](../annotation_audit/review.csv) 记录有官方参考框的候选。[新增目标预览](../annotation_audit/added.jpg) 展示新增的 40 个框。
- 如需重新比对，在完成 prepare_dataset.py 后安装 requirements-audit.txt，再运行 python experiments/audit.py。该脚本检查最新标注，写入新的 audit_output 目录，结果不会等同于旧清单。若目录已存在，请先保留旧结果并换用新副本。
- [splits.csv](../splits.csv) 固定了原始实验的划分。请在切片前划分数据，防止同一原图的局部出现在不同集合。

## 九组对比

历史实验数据见 [comparison.csv](../benchmarks/comparison.csv)。验证时使用相同的 10 张完整影像和 209 个参考框。第 1 至 6 组与第 8 组各有独立权重，另两组复用已有权重。

| 组别 | 方案 | 输入 | 批量 | 实际轮数 | AP50–95 | 权重 |
|---|---|---:|---:|---:|---:|---|
| 01 | YOLOv8n | 640 | 8 | 150 | 62.60% | 01.pt |
| 02 | YOLO11n | 640 | 8 | 113 | 64.68% | 02.pt |
| 03 | YOLO11n | 1024 | 4 | 92 | 61.66% | 03.pt |
| 04 | YOLO11s | 1024 | 2 | 79 | 61.98% | 04.pt |
| 05 | YOLO11s | 1280 | 1 | 89 | 61.24% | 05.pt |
| 06 | YOLO26s | 1024 | 2 | 70 | 63.86% | 06.pt |
| 07 | 第 2 组切片推理 | 1024 | — | — | 17.71% | 02.pt |
| 08 | YOLO11n 切片训练与推理 | 1024 | 4 | 129 | 53.28% | 08.pt |
| 09 | 整图与切片融合 | 多尺度 | — | — | 54.25% | 02.pt 和 08.pt |

- 基础训练使用 AdamW，初始学习率 0.001，上限 150 轮，早停耐心值 30，种子 42，启用 AMP。每次训练的配置和日志保存在 benchmarks/runs/组号/args.yaml 与 results.csv。
- 切片大小 1024，横纵步长 768，每张原图得到 9 块。训练保留至少 35% 可见面积的标注。合并后以 0.55 作为 NMS 阈值。在本次实验中切片表现较差，不能据此推断所有切片方法均无效。
- train.py --all 要求 CUDA 环境，下载并验证预训练权重，生成 747 张训练切片与 90 张验证切片，按顺序训练并计算指标。切片模型结构由本次整图验证结果决定，重新运行可能有差异。支持提前在 experiments/weights/ 中放入 [指定的预训练文件](../experiments/pretrained.py)。
- 仅复算 6 个整图模型的验证集阈值，可在准备好数据的干净副本中运行 python experiments/thresholds_val.py。结果保存在 experiments/thresholds_val.csv。若存在已跑完的第 6 组验证记录，脚本优先使用本轮实验权重。

## 为什么有两份测试成绩

1. 历史自动流程以验证 AP50–95 为准选中第 2 组。其置信度为 0.25 的测试记录在 [benchmarks/test.json](../benchmarks/test.json)。
2. 为兼顾计数和检出表现，后续在验证集按 0.05 步长扫描 0.05 至 0.95 的 19 档阈值。第 5 组在 0.40、0.45 和 0.50 的 F1 均为 99.76%，取中间值 0.45，再对同一测试集评估。结果为 [final_results/metrics.json](../final_results/metrics.json)。该测试集已用于过往方案的评价，不能视作新采集的外部盲测集。

![阈值与 F1](../final_results/charts/06.png)

## 指标口径

推理时先获取最低分 0.001 的候选框，模型侧 IoU 参数 0.60，随后按 0.55 再做一次 NMS，每图最多取 300 个候选。按置信度降序逐框分配尚未占用的最高 IoU 标注。AP 用完整置信度序列，AP50–95 是 IoU 0.50 至 0.95 十档 AP 的均值。本项目只有一个类别。固定阈值下的精确率、召回率、F1、误检与漏检使用 IoU ≥ 0.50。计数 MAE 是每张图绝对计数差的均值。小目标定义为原图中面积小于 128² 像素的框。推理时间包含模型调用与合并，不含预热、文件读写和绘图。

[T06](../final_results/comparison/T06.jpg) 的检测数量与手动计数相同，但有一处误检和一处漏检。高计数准确性不能替代逐框验证。AP75 约 69.09%，更严格的框定位有改进空间。

## 文件操作

~~~bash
python -m unittest discover -s tests -v
python prepare_dataset.py
python make_figures.py
python results_index.py
~~~

后两个命令按归档数据重新生成 final_results 内的图表与离线索引，不会自动使用新训练的指标。中文绘图默认使用 Microsoft YaHei 或 Noto Sans CJK SC，可通过 CHART_FONT 指定字体族。CJK_FONT 用于 Pillow 对照图，填写字体文件路径。重新运行前请留意已修改的图表。
