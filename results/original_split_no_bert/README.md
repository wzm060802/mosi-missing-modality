# 原划分、无 BERT 微调：第一组

当前唯一的正式实验为 [`cls_mean_7x7/`](cls_mean_7x7/)。使用 MOSI 原始训练/验证/测试划分的全部 1284/229/686 条样本。文本取 MMSA 冻结 BERT 特征的第 0 行 `[CLS]`（768 维）；音频和画面只平均非零有效帧，分别为 5、20 维。每维标准化仅在训练集拟合。

七个模型分别训练三个种子 11/22/33，参数互不共享：纯文本、纯音频、纯画面、`concat_drop`、`concat`、`gated`、`gated_with_no_drop`。单模态和拼接回归器沿用 `输入→64→1` 结构；gated 先把三模态分别映射到 64 维，用独立门控网络计算权重，再通过融合回归头预测。神经元 dropout 均为 0.5。`concat_drop` 和 `gated` 训练时对每条样本抽取 `p~Uniform(0,0.7)`，各模态独立按 `p` 丢弃，然后以 0.5 概率将该样本全部模态恢复；其余五组不做模态随机丢弃。

训练使用 L1 损失、AdamW、固定学习率 0.001、weight decay 0.001、batch 64、最多 120 轮、patience 18。七组各自只按全模态验证 MAE 选最佳轮次；单模态模型的完整掩码预测等价于其对应模态可用时的预测。测试使用相同的 686 条样本及共享掩码，条件为全模态、分别缺一个模态、以及每模态独立缺失概率 10%/30%/50%。测试时不执行训练用的 0.5 恢复规则；全缺失样本保留。

[Excel 总表](../实验结果总表.xlsx)的“原划分·无BERT”页是七行七列，有效模型格为 **MAE / Pearson r**。先将同一测试样本的三个种子预测取算术平均，再计算这两个指标。纯文本缺文本、纯音频缺音频、纯画面缺画面三个格子画“—”：模型唯一的输入不可用，回退输出不作为模型成绩。表格下方的训练中位数基准用全部 1284 条训练标签的中位数 0.2 恒定预测 686 条测试样本；七种条件相同，MAE 约 1.4559，Pearson 因常数预测无定义。精确结果和集成预测分别位于 [`ensemble_metrics.json`](cls_mean_7x7/ensemble_metrics.json) 和 [`ensemble_predictions.npz`](cls_mean_7x7/ensemble_predictions.npz)；训练配置、逐轮日志、权重及各种子预测也保存在实验目录。

在项目根目录运行 `python scripts/run_original_split_cls_benchmark.py --output results/original_split_no_bert/new_run` 可在新输出目录重做完整实验；`python scripts/build_first_group_excel.py` 可从正式实验保存的预测重建 Excel。
