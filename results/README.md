# 结果目录

项目结果分为“原划分·无BERT”“微调BERT”“重新调整划分·无BERT”三组。[Excel 总表](实验结果总表.xlsx) 的前三页依次给出 7×7、4×7、7×7 的**三种子平均预测所得 MAE / Pearson**，第四页逐条记录 2199 条样本的重划分归属。单模态模型在自身模态缺失时不计模型成绩，格子画“—”；表格下方另列训练中位数基准。

| 目录 | 当前用途 |
| --- | --- |
| [`original_split_no_bert/`](original_split_no_bert/) | 新第一组正式结果；文本 `[CLS]`，音视频有效帧均值，原始完整划分 |
| [`bert_finetune/last_layers_cls_4x7/`](bert_finetune/last_layers_cls_4x7/) | 新第二组正式结果；BERT 最后 1/2 层 × gated/纯文本，原始完整划分 |
| [`group_stratified/cls_full_median_matched_7x7/`](group_stratified/cls_full_median_matched_7x7/) | 新第三组正式结果；全部 2199 条样本，视频不交叉，三组标签中位数均为 0.0 |

各正式目录都保存完整配置、逐轮记录、权重和各种子预测。`ensemble_metrics.json` 和 `ensemble_predictions.npz` 是逐样本预测集成的数值依据。第三组的完整划分及标签统计保存在 [`cls_text_group_median/`](../data/processed/gated_new/cls_text_group_median/)；其 `assignments.csv` 和 Excel“重划分明细”页记录每条样本的原集合、新集合、视频 ID 与标签。
