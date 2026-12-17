# U-Net 单目深度估计

输入单张室内 RGB，回归数据包提供的 8 位深度标签。输出单位为灰度级。实测环境为 Python 3.10、PyTorch 2.7.1 CPU，推理也支持 CUDA 版 PyTorch。

## 目录

| 路径 | 内容 |
| --- | --- |
| config/experiment.json | 输入大小、随机种子、划分、网络通道与训练参数 |
| data/RGB、data/Depth | 原始配对的 PNG |
| data/processed | 两个 uint8 数组、逐图划分清单和有效像素统计 |
| src/depth_estimation | 图像预处理、U-Net 与指标 |
| scripts | 预处理、训练、评估、预测、绘图和报告入口 |
| outputs/runs | 学习率对照的逐轮日志和固定验证样本的中间预测 |
| outputs/best.pt、outputs/selection.json | 验证 RMSE 最低的权重及其选择记录 |
| outputs/evaluation.json、outputs/per_image.csv | 留出集、两个训练集基线、分段和逐图指标 |
| outputs/predictions | 无标签测试图像在原文件坐标下的预测 |
| pic | 报告插图 |

## 复现

在项目根目录运行，当前机器可直接使用已有的 `.venv/bin/python`。新环境先安装 requirements.txt 中的依赖。

```bash
source .venv/bin/activate
python -m scripts.prepare_data
python -m scripts.train
python -m scripts.evaluate
python -m scripts.predict
python -m scripts.make_figures
python -m scripts.report_content
```

训练会重建日志并替换最优权重。评估只读取已选权重。缓存轴顺序为 NHWC / NHW，清单的 index 对应数组首轴，RGB 与灰度标签均除以 255 后参与训练。只在非零标签上评估。原始测试目录共 145 张图，无深度真值。

对普通正向照片推理时传入 `--upright`，对数据包侧置 PNG 使用默认坐标约定。输出为与输入等大的 8 位单通道 PNG。

```bash
python -m scripts.predict /path/to/photo.jpg --upright --output outputs/single
```

Word 排版采用原项目的 DOCX 模板。安装 olefile、lxml、Pillow 后运行 `python -m scripts.word_report`。Word 目录含 PAGEREF 域，可在重新排版后更新整个目录。报告中嵌入 Equation.DSMT4 公式对象。绘图默认优先使用宋体，系统未安装时使用思源宋体风格的 Noto Serif CJK SC。

扩写版报告的附图由 `python -m scripts.report_figures` 从缓存、训练日志和入选权重生成。论文原图见 Ronneberger 等（2015）第 2 页 Fig. 1，项目中保留裁出的原图供排版引用。公式图片位于 `pic/equations`，移动 Markdown 时请连同 `pic` 一起移动。Word 以标准行内图片显示公式，编号旁的 MT 标记对应可在安装 MathType 的 Word 中双击的 Equation.DSMT4 源对象。公式图和源对象的对应表达式由 `scripts/report_equations.py` 统一管理，修改后重新生成插图和报告即可同步。

## 误差复核与改进模型

沿用同一划分和 128 × 96 预测网格。改进模型冻结 ImageNet 预训练的 ResNet-18 编码器，训练带跳跃连接的 U-Net 解码器。训练时首次运行需能下载 torchvision 官方权重，使用已经保存的本项目权重进行推理只需读取本地文件。训练和推理入口如下。

```bash
python -m scripts.check_depth_alignment
python -m scripts.train_resnet_unet
python -m scripts.evaluate --model resnet_unet
python -m scripts.predict --model resnet_unet
python -m scripts.compare_depth_models
```

改进模型的权重、逐轮日志、评估和 145 张测试预测分别保存在 `outputs/resnet_unet` 下。原实验仍可通过默认的 `--model unet` 复现。

### 256 × 192 编码器微调实验

从 `outputs/resnet_unet/best.pt` 继续训练。直接从原始配对 PNG 构建高分辨率输入，沿用原训练、验证和留出清单。解冻 layer3、layer4，并更新解码器。文件保存在 `outputs/resnet_unet_256`。

```bash
python -m scripts.finetune_depth
python -m scripts.finetune_depth --finish
python -m scripts.evaluate_depth_256
python -m scripts.predict --model resnet_unet_256
python -m scripts.report_content
python -m scripts.word_report
```

`comparison.json` 给出 256 × 192 和 128 × 96 两个共同评估网格上的成对指标、固定床柱局部和高灰度样本的数值。图 6-5 至图 6-8 的来源是同一批留出图像。
