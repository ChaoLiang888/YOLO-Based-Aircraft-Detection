# 来源、许可与发布范围

## Airbus 影像及衍生资料

- 数据集为 **Airbus Aircrafts Detection Sample Dataset**，由 jeffaudi 为 [Airbus DS Intelligence](https://www.intelligence-airbusds.com/) 整理。影像来自 Airbus Pléiades，原始标注由 Appen 提供。请保留 [原始说明](raw_data/README.md) 与 [原始许可全文](raw_data/LICENSE.txt)。
- 本工程附带原始样本、人工框、对照图、误差裁剪及可视化。新增处理包括人工重标、类别转换、划分、绘制标注与模型框、切片和缩放。原始影像与基于该数据集改编的资料按 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) 署名、非商业、相同方式共享。请在再分发时保留署名、许可链接和改动说明。本项目与数据提供方没有背书关系。
- 本工程供非商业教学和实验复现使用。请勿将整包视为可无条件商用的通用代码模板。

## 代码与权重

- 模型基于 [Ultralytics](https://github.com/ultralytics/ultralytics) 与 [官方发布的预训练权重](https://github.com/ultralytics/assets/releases/tag/v8.4.0) 微调。保留 [Ultralytics 随附的 GNU AGPLv3 文本](licenses/Ultralytics-AGPL-3.0.txt) 和权重内的来源信息。上游组件按各自许可使用。
- weights/ 中保留 7 份最佳模型。为便于迁移已替换训练元数据中的本机目录，参数张量未改变。训练入口、模型参数和数据处理流程随工程提供。仅加载可信的 .pt 文件。
- 上游许可文本不代表已替项目作者另行指定原创代码的许可。作者应在公开发布前确认原创代码与模型适用的分发条款及课程的公开要求。不要将数据许可套用于第三方代码。
