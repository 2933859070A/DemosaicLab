# 推测补全

推测补全是独立于 Lada 的可选后处理，不是对马赛克原始内容的证据性恢复。它根据局部标注数据和 Lada 中间结果学习在目标掩膜内生成较合理的纹理与颜色，默认关闭。

## 数据和训练

1. 在“数据准备”页生成包含 `train/meta`、`train/lq`、`train/gt` 以及对应 `val` 目录的局部标注切片。
2. 同一个源视频的所有切片必须只进入 train 或 val。训练开始时会读取 metadata 的 `source` 并拒绝跨集合泄漏。
3. 点击“训练推测补全模型”，或运行：

```powershell
python -m lab.cli speculative-train --data-root datasets/clips --output models/trained/speculative_completion.pth --device cuda
```

训练会先用 Lada v1.2 生成中间输入，再训练独立网络。验证用同一批帧、同一掩膜比较纯 Lada 和开启推测补全后的平均绝对误差（0–1，越低越好）。新权重分别保存 `val_lada_l1` 和 `val_l1`，并用 `val_frames` 记录有效验证帧数。旧权重通常只有 `val_l1`。判断视频效果还要看同一段动作中方块边缘和帧间闪烁是否改善。

## 推理

图片和视频修复页的“推测补全（实验）”默认关闭。勾选后流程为：

```text
Lada 马赛克修复 -> 中间结果 -> 推测补全 -> 最终输出
```

命令行可显式启用：

```powershell
python -m lab.cli infer-image --input input.png --output output.png --speculative-model models/trained/speculative_completion.pth
python -m lab.cli infer-video --input input.mp4 --output output.mp4 --engine source --speculative-model models/trained/speculative_completion.pth
```

推测模型只接收并修改检测/标注掩膜内的像素，非目标区域保持 Lada 中间结果。它可能产生自然但不属于原片的细节，因此默认关闭，结果应与未启用推测补全的中间视频进行 A/B 对比。
