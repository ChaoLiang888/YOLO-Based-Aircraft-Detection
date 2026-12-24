# YOLO11s 卫星影像飞机检测与计数

输入一张机场俯拍图或一个图片文件夹，输出带框图片、逐图计数和目标坐标。模型已训练好，安装依赖后可以离线识别。

**[下载识别包 v1.0.0](https://github.com/SyMKG/YOLO-Based-Aircraft-Detection/releases/download/v1.0.0/aircraft-detection-v1.0.0.zip)** · [下载完整实验工程](https://github.com/SyMKG/YOLO-Based-Aircraft-Detection/archive/refs/tags/v1.0.0.zip) · [查看示例结果](final_results/comparison/T02.jpg)

只想识别图片，请下载识别包并完整解压，按包内 `开始使用.txt` 操作。下方命令适用于两个版本。

## 1. 准备环境

安装 [Miniconda](https://www.anaconda.com/docs/getting-started/miniconda/install) 后，Windows 打开 **Anaconda Prompt**。假设解压后的文件夹是 `D:\aircraft`，请把下面的路径换成实际包含 `detect.py` 的目录。macOS 或 Linux 在终端中使用 `cd` 进入该目录。

~~~bat
cd /d "D:\aircraft"
dir detect.py
~~~

首次使用需要联网安装依赖。以下命令使用 Python 3.12，在 Windows 或 Linux 上安装 CPU 版 PyTorch，无需显卡。已有匹配环境可直接进入第 2 步。

~~~bash
conda create -n aircraft-yolo python=3.12 -y
conda activate aircraft-yolo
python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
~~~

下次打开终端，只需进入相同目录并执行 `conda activate aircraft-yolo`。需要 NVIDIA GPU 时，请在新环境中按 [PyTorch 安装说明](https://pytorch.org/get-started/previous-versions/) 选择适配驱动的 2.4.1 版本替换上面的 CPU 安装命令，再安装其余依赖。

## 2. 跑通示例

~~~bash
python detect.py --source raw_data/images/22457f2e-a740-4719-9512-056749695281.jpg --device cpu
~~~

本机 CPU 实测检出 **7 架**。打开终端最后一行显示的 `detections/日期_时间/` 目录，先看 `images/` 里的绿色检测框，再打开 `counts.csv` 核对数量。不同设备可能产生少量数值差异。

## 3. 换成自己的图片

把一张机场俯拍图放到程序旁边并命名为 `airport.jpg`，或创建 `my_images` 文件夹放入多张图片。下面两条命令任选一条。

~~~bash
python detect.py --source "airport.jpg"
python detect.py --source "my_images"
~~~

也可以使用带引号的完整路径。批量处理只读取该目录第一层的 JPG、JPEG、PNG、BMP、TIF 和 TIFF。程序自动选择可用的 CUDA 显卡或 CPU，保留原图，每次新建结果目录。

| 输出 | 用途 |
|---|---|
| `images/` | 查看飞机位置及置信度 |
| `counts.csv` | 用 Excel 查看每张图的数量与推理时间 |
| `boxes.csv` | 获取类别、置信度及原图像素坐标（左、上、右、下） |
| `settings.json` | 核对本次权重、阈值与输入尺寸 |

**漏检或误检怎么办？** 默认阈值为 0.45。漏检多可尝试在命令末尾加 `--conf 0.30`，误检多可试 `--conf 0.60`。请对照原图复核。模型只检测飞机，不区分机型，尚未验证无人机斜拍或地面侧拍场景。

**运行失败？** 提示找不到图片时检查路径和扩展名。缺少模块时确认已激活环境，再执行 `python -m pip install -r requirements.txt`。显存不足时追加 `--device cpu`。请保留 `weights/05.pt` 的相对位置，只加载可信来源的权重。

![从左至右为原图、手动标注和 YOLO11s 检测结果](final_results/comparison/T08.jpg)

*测试图 T08，密集停机坪的 51 架飞机全部匹配。影像来自 Airbus DS Intelligence，本项目添加标注和检测框。影像及其衍生图按 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) 分享，仅限非商业用途。*

## 最终结果

第 5 组 YOLO11s，输入 1280，工作阈值 0.45。在 10 张测试图的 249 架飞机中，正确匹配 247 架，误检 1 处，漏检 2 架。

| Precision | Recall | F1 | AP50 | AP50–95 | 每图计数 MAE |
|---:|---:|---:|---:|---:|---:|
| 99.60% | 99.20% | 99.40% | 99.49% | 61.96% | 0.10 架 |

[逐图统计](final_results/by_image.csv) · [误差定位](final_results/errors.csv) · [九组对比](benchmarks/comparison.csv) · [模型选择与局限](docs/EXPERIMENTS.md) · [数据和许可](NOTICE.md)

下载或克隆到本地后，可以直接双击 [final_results/index.html](final_results/index.html) 离线查看全部图表和对照图。GitHub 文件预览会显示 HTML 源码。

## 进阶 · 训练与复现（仅完整工程）

<details>
<summary>展开实验步骤、目录导航与图表</summary>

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

</details>
