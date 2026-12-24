# 卫星俯拍图像飞机检测与计数

基于 Airbus 真实卫星影像和自制 YOLO 标注，用 Python 完成飞机定位、计数、误差分析以及整图与切片检测对比。项目提供 7 个训练好的模型、9 组实验、114 条阈值测试记录与 12 张实验图表。无需重训即可运行。

![从左至右为原图、手动标注和 YOLO11s 检测结果](final_results/comparison/T08.jpg)

*测试图 T08，密集停机坪的 51 架飞机全部匹配。影像来自 Airbus DS Intelligence，本项目添加标注和检测框。影像及其衍生图按 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) 分享，仅限非商业用途。*

## 最终结果

第 5 组 YOLO11s，输入 1280，工作阈值 0.45。在 10 张测试图的 249 架飞机中，正确匹配 247 架，误检 1 处，漏检 2 架。

| Precision | Recall | F1 | AP50 | AP50–95 | 每图计数 MAE |
|---:|---:|---:|---:|---:|---:|
| 99.60% | 99.20% | 99.40% | 99.49% | 61.96% | 0.10 架 |

[逐图统计](final_results/by_image.csv) · [误差定位](final_results/errors.csv) · [九组对比](benchmarks/comparison.csv) · [模型选择与局限](docs/EXPERIMENTS.md) · [数据和许可](NOTICE.md)

下载或克隆到本地后，可以直接双击 [final_results/index.html](final_results/index.html) 离线查看全部图表和对照图。GitHub 文件预览会显示 HTML 源码。

## 快速运行

建议使用 Python 3.12。原实验环境为 Windows、Python 3.12.4、PyTorch 2.4.1、CUDA 12.4、RTX 3060 Laptop 6 GB。已有兼容环境时可以跳过安装。

~~~bash
conda create -n aircraft-yolo python=3.12 -y
conda activate aircraft-yolo
python -m pip install -r requirements.txt
python detect.py --source raw_data/extras
~~~

使用 NVIDIA GPU 时，先按 [PyTorch 安装说明](https://pytorch.org/get-started/previous-versions/) 安装与本机驱动兼容的 torch 和 torchvision。原实验可在安装 requirements 前执行以下命令。

~~~bash
python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu124
~~~

模型默认使用 [weights/05.pt](weights/05.pt)，无 CUDA 时回退到 CPU。安装依赖后推理不需要联网。只加载来自可信来源的 PyTorch 权重。

~~~bash
python detect.py --source raw_data/images/980b5831-43b7-4adb-9e4b-67d6cff3ef68.jpg
python detect.py --source raw_data/extras --device cpu
python detect.py --source raw_data/extras --weights weights/06.pt --imgsz 1024 --conf 0.50
python detect.py --help
~~~

结果写入 detections/时间戳/。images/ 为带置信度的检测图，counts.csv 为逐图计数和推理耗时，boxes.csv 为原图像素坐标，settings.json 保存本次参数。可用 --output 指定新目录。程序拒绝覆盖已有目录。

## 复现固定模型的测试成绩

在项目根目录依次运行。无需重训或下载数据。第二步的输出目录必须尚未存在。

~~~bash
python prepare_dataset.py
python detect.py --source dataset_v2/images/test --output reproduced --candidates
python verify_final.py reproduced
~~~

比较 reproduced/metrics.json 与 [已存档结果](final_results/metrics.json)。硬件、精度和版本不同可能影响耗时与边界预测。verify_final.py 对应第 5 组既定参数，使用测试标注进行离线评估。Linux 生成中文对照图需安装 Noto Sans CJK，或设置 CJK_FONT 为中文字体文件路径。Windows 默认使用微软雅黑。

## 数据与训练

| 集合 | 图片 | 飞机框 |
|---|---:|---:|
| train | 83 | 2840 |
| val | 10 | 209 |
| test | 10 | 249 |
| 合计 | 103 | 3298 |

原图为 2560 × 2560。manual_labels/ 中 airplane 对应 LabelImg 类别 15。整理脚本以种子 42 打乱排序后的图片，将副本中的类别转换为 0，输出 dataset_v2/ 与 data_v2.yaml。[划分清单](splits.csv) 含每张原图的 SHA-256。官方 CSV 仅供辅助核对，6 张 extras 不参与训练和计分。

~~~bash
python train.py
~~~

以上命令按第 5 组配置重训，需 CUDA GPU。重训前会从 Ultralytics 官方仓库获取预训练参数并核验 SHA-256。完整九组实验请在新的工作副本中执行以下命令。

~~~bash
python train.py --all
~~~

训练输出位于 experiments/runs/，动态对比表为 experiments/index.html。仓库内的 weights/ 和 benchmarks/ 保留已完成的实验。新训练结果不会自动替换默认模型。完整流程与阈值选择见 [实验指南](docs/EXPERIMENTS.md)。

## 目录导航

| 路径 | 内容 |
|---|---|
| [detect.py](detect.py) · [verify_final.py](verify_final.py) | 独立推理、逐框匹配与误差复核 |
| [raw_data](raw_data) · [manual_labels](manual_labels) | 原始影像、来源声明、官方记录和修订后的人工标注 |
| [annotation_audit](annotation_audit) | 修订前标注、复核页面、局部对照与修订记录 |
| [weights](weights) · [benchmarks](benchmarks) | 7 个最佳权重、训练曲线原始值和评估记录 |
| [experiments](experiments) | 训练、切片、阈值扫描、对比与标注检查代码 |
| [final_results](final_results) | 最终模型的原始预测、指标、图片与图表 |
| [make_figures.py](make_figures.py) · [results_index.py](results_index.py) | 生成 PNG、SVG 和离线索引 |
| [tests](tests) | 数据、权重与结果一致性测试 |

![实验图表总览](final_results/overview.jpg)

本项目按图片划分，部分机场可能在多个日期重复出现。测试集仅含 10 张图，结果不能直接代表对陌生机场的泛化性能。发布或复用前请阅读 [许可与来源说明](NOTICE.md)。
