"""Generate the report subsection from the fixed high-resolution comparison."""
import json
from src.depth_estimation.data import ROOT

def change(a,b):
    return ("下降" if b<a else "上升")+f"{abs(b-a):.2f}"

def section():
    folder=ROOT/"outputs/resnet_unet_256"
    r=json.loads((folder/"comparison.json").read_text())
    best=json.loads((folder/"selection.json").read_text())
    native=r["grid256"]; low=r["grid128"]; post=r["post"]; hi=r["high_example"]
    old,new=post["old"],post["new"]
    lines=[]
    for resolution,stats in [("256 × 192",native),("128 × 96",low)]:
        for mode,label in [("old","上版"),("new","本版")]:
            m=stats[mode]
            lines.append(f"| {resolution} | {label} | {m['overall']['mae']:.2f} | {m['overall']['rmse']:.2f} | {m['high']['mae']:.2f} | {m['high']['bias']:.2f} |")
    results="\n".join(lines)
    contrast_before=abs(old["contrast"]-post["truth_contrast"])
    contrast_after=abs(new["contrast"]-post["truth_contrast"])
    tighter = contrast_after<contrast_before
    better_edge = new["boundary_gradient_mae"]<old["boundary_gradient_mae"]
    post_summary = ("柱身与背景的灰度差更接近真值" if tighter else "柱身与背景的灰度差未更接近真值")
    post_summary += ("，边界差分误差也下降" if better_edge else "，但边界差分误差仍未下降") if tighter else ("，但边界差分误差有所下降" if better_edge else "，边界差分误差也未下降")
    high_summary = ("高灰度区域的平均绝对误差下降" if native["new"]["high"]["mae"]<native["old"]["high"]["mae"] else "高灰度区域的平均绝对误差未下降")
    delta=r["encoder_max_parameter_change"]
    return f"""### 6.5 提高输入分辨率与编码器微调

为检验缩小时损失的空间细节是否仍可学习，将训练和推理网格由宽 128、高 96 提高到宽 256、高 192。重新从原始 PNG 转置后读取，RGB 采用双线性缩放，标签采用最近邻缩放。训练、验证、留出图像编号与上一版完全相同。以第 6.4 节冻结编码器实验的第 13 轮权重初始化本次模型，共完成 12 轮微调。前 8 轮结束后训练进程中断，随后从前 8 轮中验证 RMSE 最低的第 5 轮权重恢复，重置优化器，以第 9 至 12 轮对应的较低学习率完成余下 4 轮。解冻 ResNet-18 的 layer3 和 layer4，并训练解码器；浅层参数和全部编码器批归一化运行统计量保持固定。实际可学习的最细回归网格由 64 × 48 提升到 128 × 96，最后一步仍用双线性插值生成输出。

使用 AdamW、批量大小 16、权重衰减 0.0001。编码器初始学习率为 0.00005，解码器为 0.0002，两者共用余弦衰减比例。沿用上一版的逐像素误差和梯度损失，横向翻转同步作用于 RGB 与标签。按新网格验证 RMSE 选中第 {best['epoch']} 轮，验证 MAE 为 {best['val_mae']:.2f}，RMSE 为 {best['val_rmse']:.2f}。留出图和床柱局部指标均未用于选择轮次。将入选权重与初始化权重逐项比较，浅层参数最大绝对改变量为零，layer3 和 layer4 分别为 {delta['layer3']:.5f} 和 {delta['layer4']:.5f}。

表 7 同一批 149 张留出图在两种公共网格下的误差（灰度级）

| 评估网格 | 模型 | 整体 MAE | 整体 RMSE | 高灰度 MAE | 高灰度偏差 |
| --- | --- | --- | --- | --- | --- |
{results}

表中上版指第 6.4 节的 128 × 96 冻结编码器模型，本版指高分辨率微调模型。以 256 × 192 为主要评估网格，将上版浮点预测双线性放大，两版使用同一份从原始标签采样得到的真值和同一有效掩膜。在 {native['new']['overall']['pixels']:,} 个有效像素上，整体 MAE {change(native['old']['overall']['mae'],native['new']['overall']['mae'])} 灰度级；149 张图中有 {r['images_improved']} 张的单图 MAE 降低。为与历史指标复核，表 7 还将新预测缩回 128 × 96 并使用旧缓存标签重新计分。只在同一网格内横向比较两版模型。

![图6-5 固定留出样本的高分辨率微调前后对照](pic/hires_cases.png)

图6-5 按此前报告的顺序展示卧室、厨房、台面三张固定样本。深度与绝对误差共用 0 至 255 的显示尺度。颜色较暗的误差区表示绝对偏差较小，有效性由标签决定。下文分别考察狭窄物体的轮廓、高灰度区域的幅值，避免以整图均值代替局部判读。

### 6.6 床柱轮廓与高灰度区域

图6-6 放大 image_1113 前景床柱的同一位置。以 256 × 192 网格左上角为坐标原点，在 x 为 68 至 80、y 为 32 至 84 的矩形内，以真实灰度 1 至 64 定义柱身核心，共 {post['core_pixels']} 个有效像素。橙框为取样矩形，掩膜进一步排除零值及背景。另在相同行段取 x 为 58 至 66 与 84 至 92 的有效背景像素，计算“两侧背景均值减去核心均值”。这个量反映模型能否恢复细暗柱与亮背景之间的灰度跃变。

![图6-6 床柱取样区域、真实标签及两版预测的局部放大](pic/hires_post.png)

柱身核心 MAE 从 {old['core_mae']:.2f} 变为 {new['core_mae']:.2f}；该卧室整图 MAE 则从 {old['image_mae']:.2f} 变为 {new['image_mae']:.2f}。真实柱身与背景的对比为 {post['truth_contrast']:.2f}，两版预测对比分别为 {old['contrast']:.2f} 和 {new['contrast']:.2f}，对比误差{change(contrast_before,contrast_after)} 灰度级。图6-7 取 y = 55 的同一行绘制灰度剖面；中间的谷底对应柱身，两侧回升段对应物体边界。

![图6-7 床柱水平剖面上的真实灰度和两版预测](pic/hires_profile.png)

在同一 y 行段、横坐标 64 至 83 内，选择两端均有效且真值水平差分绝对值至少 32 的相邻像素对。共 {post['boundary_pairs']} 对边界采样的带符号水平差分 MAE 从 {old['boundary_gradient_mae']:.2f} 变为 {new['boundary_gradient_mae']:.2f}，反映预测对跃变方向和幅值的恢复程度。该测量针对一张图的一根床柱，不能外推到全部细小物体。

整个留出集共有 {native['new']['high']['pixels']:,} 个真实标签处于 193 至 255 的像素。高灰度 MAE 从 {native['old']['high']['mae']:.2f} 变为 {native['new']['high']['mae']:.2f}，平均偏差从 {native['old']['high']['bias']:.2f} 变为 {native['new']['high']['bias']:.2f}，负值表示低估。图6-8 从上述三张固定图中选择高灰度像素最多的 {hi['id']}，白色掩膜内有 {hi['pixels']:,} 个像素。其高灰度 MAE 从 {hi['old_mae']:.2f} 变为 {hi['new_mae']:.2f}。误差图中的掩膜外区域统一置黑。

![图6-8 真实高灰度区域与新旧绝对误差](pic/hires_high.png)

就这根床柱而言，{post_summary}，但预测对比仅为真实对比的 {100*new["contrast"]/post["truth_contrast"]:.1f}%。新预测把柱身及其周围同时提亮，真实剖面中狭窄而陡峭的谷底仍未恢复。床柱核心误差反而增大，这解释了整图改善与柱身深度变差可以同时发生。从整个留出集看，{high_summary}，但高灰度的平均低估量仍超过 55 灰度级。本轮同时改变输入分辨率、编码器可训练范围和后续训练过程，表 7 反映三者共同作用下的变化。所用留出图已在前次实验中查看，结论适用于同图配对比较；灰度级仍不能直接转换为物理距离。
"""
