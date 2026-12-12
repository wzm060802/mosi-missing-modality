# MOSI 模态缺失情感分析

项目按三组整理：**原划分·无BERT**、**微调BERT** 和 **重新调整划分·无BERT**。结果总表在 [`results/实验结果总表.xlsx`](results/实验结果总表.xlsx)：三个结果页依次为 7×7、4×7、7×7；另有“重划分明细”页记录全部 2199 条样本的集合归属。有效模型格是三个种子**先平均逐样本预测，再计算**的 MAE / Pearson r；单模态模型遇到自身输入缺失时画“—”，表格下方单列训练中位数基准。各组状态见 [`results/README.md`](results/README.md)。

## 第一组：原划分·无BERT

使用 MMSA 预提取的 CMU-MOSI 特征及原始 train/valid/test 划分，保留全部 **1284/229/686** 条样本。文本使用冻结 BERT 特征的第 0 行 `[CLS]`（768 维，已核对对应 token ID）；音频、画面分别对非零有效帧求均值（5/20 维）。训练集逐维拟合的标准化参数应用到验证和测试集，不把 50 个时间位置分为前后两段。

七个模型各自独立训练，种子为 11、22、33：纯文本、纯音频、纯画面、`concat_drop`、`concat`、`gated`、`gated_with_no_drop`。单模态和拼接模型使用输入→64→1 的 MLP；gated 模型先投影三模态，再用独立门控网络算权重，融合后通过回归头。神经元 dropout 都是 0.5。`concat_drop` 和 `gated` 在训练时对每条样本先抽 `p~Uniform(0,0.7)`，三模态独立按 `p` 丢弃，再以 0.5 概率恢复为全模态；其余模型训练时不随机丢模态。训练损失为 L1，优化器为 AdamW，学习率固定为 0.001。

每个种子的最佳权重只按**全模态验证 MAE**选择；单模态模型在此条件下只读取自身模态。测试使用同一批 686 条片段和共享缺失掩码：全模态、分别缺文本/音频/画面，以及每个模态独立以 10%/30%/50% 概率缺失。测试掩码没有训练时的 0.5 恢复步骤；全部模态缺失的样本也保留。更完整的配置和结果目录见 [`results/original_split_no_bert/README.md`](results/original_split_no_bert/README.md)。

## 第二组：微调 BERT

使用同一批 1284/229/686 条样本，分别训练最后 1 层和最后 2 层 BERT 的 gated、纯文本模型，共四种配置，每种用三个种子。BERT-base-uncased 的嵌入层和其余编码层冻结并缓存；文本取最后隐藏状态的 `[CLS]` 行（768 维），音视频沿用第一组的有效帧均值（5/20 维）。纯文本头仍为 768→64→1；gated 仍分别投影三模态后学习融合权重。头部 dropout 为 0.5；gated 使用与第一组相同的随机丢模态及 0.5 全恢复规则。

训练使用 L1、AdamW、微批大小 4、梯度累积 8 次，BERT 与模型头学习率分别为 2e-5、5e-4。最多 25 轮，patience 为 8；每种子只按全模态验证 MAE 选择权重。七种测试条件与第一组使用完全相同的样本和掩码，Excel 仍记录三个种子逐样本平均预测的 MAE / Pearson。

## 第三组：重新调整划分·无BERT

保留全部 2199 条原始样本，按原视频整组分配为训练 **1285**、验证 **231**、测试 **683** 条，三组情感标签中位数均为 **0.0**。划分只依据标签分布、视频分组和样本数确定，不用模型测试成绩挑选。文本仍取 MMSA 预提取特征的 `[CLS]` 第一行，音视频仍取非零有效帧均值；三模态标准化均只用新训练集重新拟合。七个模型、三种种子、随机模态缺失、优化器、dropout、验证选轮及七种测试条件与第一组相同，每个模型从头训练。结果目录为 [`results/group_stratified/cls_full_median_matched_7x7/`](results/group_stratified/cls_full_median_matched_7x7/)；Excel 的“重划分明细”页逐条记录原集合、新集合、视频 ID 和情感分数。由于测试样本改变，第三组与第一组的 MAE 可用于观察划分影响，不能视为同一测试集上的模型提升。

## 复现第一组

在项目根目录安装 Python 3.10+ 和依赖后运行：

```powershell
python -m pip install -e ".[excel]"
python scripts/download_data.py
python -m mosi_mvp.cli prepare --output data/processed/gated_new/control
python scripts/prepare_cls_text.py
python scripts/run_original_split_cls_benchmark.py --output results/original_split_no_bert/reproduce
```

设备按 CUDA → XPU → CPU 自动选择，也可以向训练脚本传入 `--device cpu` 等指定设备。已有正式实验位于 `results/original_split_no_bert/cls_mean_7x7/`；重建其 Excel 可运行 `python scripts/build_first_group_excel.py`。运行测试可用 `python -m pytest -q`。

复现 BERT 组时，先安装 `python -m pip install -e ".[bert,excel]"`，再运行 `python scripts/download_bert.py`、`python scripts/prepare_bert_tokens.py --prepared data/processed/gated_new/cls_text_original` 和 `python scripts/run_bert_last_layers_benchmark.py`；训练完成后用 `python scripts/build_bert_group_excel.py` 更新总表。复现第三组时，在独立副本中依次运行 `python scripts/prepare_median_matched_cls_split.py`、`python scripts/run_median_matched_cls_benchmark.py` 和 `python scripts/build_median_matched_excel.py`；脚本会阻止覆盖现有正式数据和训练结果。

BERT 实验 checkpoint 随仓库保存。原始 MOSI 数据和预训练 BERT 权重不提交到 Git，按上面的下载脚本获取。
