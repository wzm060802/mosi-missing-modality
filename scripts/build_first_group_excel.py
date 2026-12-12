"""Build the first group's 7-by-7 ensemble result workbook.

Each cell scores the mean of three per-sample predictions. When formal BERT
and median-matched results exist, restore their worksheets after rebuilding.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mosi_mvp.evaluation import metrics  # noqa: E402


RUN = ROOT / "results/original_split_no_bert/cls_mean_7x7"
BOOK = ROOT / "results/实验结果总表.xlsx"
MODELS = (
    ("text", "纯文本"),
    ("audio", "纯音频"),
    ("vision", "纯画面"),
    ("concat_drop", "concat_drop"),
    ("concat", "concat"),
    ("gated", "gated"),
    ("gated_with_no_drop", "gated_with_no_drop"),
)
CONDITIONS = (
    ("complete", "全模态"),
    ("missing_text", "缺文本"),
    ("missing_audio", "缺音频"),
    ("missing_vision", "缺画面"),
    ("random_0.1", "随机缺失 10%"),
    ("random_0.3", "随机缺失 30%"),
    ("random_0.5", "随机缺失 50%"),
)
NO_INPUT_CELLS = {
    ("text", "missing_text"),
    ("audio", "missing_audio"),
    ("vision", "missing_vision"),
}


def build_workbook(run: Path = RUN, output: Path = BOOK) -> dict:
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    model_names = [name for name, _ in MODELS]
    assert config["models"] == model_names, "Unexpected model order"
    assert config["seeds"] == [11, 22, 33], "Expected three specified seeds"
    assert config["missing_rates"] == [0.1, 0.3, 0.5]
    assert config["selection_condition"] == "complete"
    assert config["complete_training_fraction"] == 0.5
    assert config["dropout"] == 0.5
    assert config["input_dims"] == {"text": 768, "audio": 5, "vision": 20}

    table = {}
    ensemble_arrays = {}
    with np.load(ROOT / "data/processed/gated_new/cls_text_original/pooled_features.npz", allow_pickle=False) as prepared:
        assert len(prepared["train_y"]) == 1284
        train_median = float(np.median(prepared["train_y"]))
    with np.load(run / "test_predictions.npz", allow_pickle=False) as archive, np.load(
        run / "test_masks.npz", allow_pickle=False
    ) as masks:
        target = archive["y"]
        ids = archive["id"]
        assert len(target) == len(ids) == 686
        np.testing.assert_array_equal(ids, masks["id"])
        assert set(masks.files) == {"id", *(name for name, _ in CONDITIONS)}
        ensemble_arrays.update(y=target, id=ids)
        baseline_predictions = np.full(target.shape, train_median, dtype=np.float32)
        baseline = metrics(target, baseline_predictions)
        assert baseline["pearson"] is None
        ensemble_arrays["train_median"] = baseline_predictions
        for model, _ in MODELS:
            table[model] = {}
            for condition, _ in CONDITIONS:
                keys = [f"{model}__{seed}__{condition}" for seed in config["seeds"]]
                predictions = np.stack([archive[key] for key in keys], axis=0)
                assert predictions.shape == (3, 686)
                averaged = predictions.mean(axis=0)
                result = metrics(target, averaged)
                assert result["n"] == 686
                if (model, condition) in NO_INPUT_CELLS:
                    assert result["pearson"] is None
                    assert abs(result["mae"] - baseline["mae"]) < 1e-5
                    table[model][condition] = {"mae": None, "pearson": None, "reason": "only input modality absent; see train-median baseline"}
                else:
                    table[model][condition] = {"mae": result["mae"], "pearson": result["pearson"]}
                ensemble_arrays[f"{model}__{condition}"] = averaged

    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "原划分·无BERT"
    sheet.sheet_view.showGridLines = False
    sheet.freeze_panes = "B2"
    sheet.column_dimensions["A"].width = 25
    sheet.cell(1, 1, "模型 / 测试条件")
    for col, (_, label) in enumerate(CONDITIONS, 2):
        sheet.cell(1, col, label)
        sheet.column_dimensions[chr(ord("A") + col - 1)].width = 21
    for row, (model, label) in enumerate(MODELS, 2):
        sheet.cell(row, 1, label)
        for col, (condition, _) in enumerate(CONDITIONS, 2):
            result = table[model][condition]
            if (model, condition) in NO_INPUT_CELLS:
                sheet.cell(row, col, "—")
            else:
                pearson = "—" if result["pearson"] is None else f"{result['pearson']:.4f}"
                sheet.cell(row, col, f"{result['mae']:.4f} / {pearson}")
    sheet.cell(10, 1, "训练中位数基准")
    for col in range(2, 9):
        sheet.cell(10, col, f"{baseline['mae']:.4f} / —")
    sheet.row_dimensions[10].height = 29
    sheet.row_dimensions[1].height = 30
    for row in range(2, 9):
        sheet.row_dimensions[row].height = 29
    for row in sheet.iter_rows(min_row=1, max_row=10, max_col=8):
        for cell in row:
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            if cell.row in {1, 10} or cell.column == 1:
                cell.fill = PatternFill("solid", fgColor="E3F2DC" if cell.row == 10 else "DCEAF6")
                cell.font = Font(bold=True, color="1A365D")
    sheet.cell(12, 1, "主表的“—”：单模态模型唯一的输入模态缺失，因此不把回退预测记作模型成绩。")
    sheet.cell(13, 1, f"基准：用全部 1284 条训练标签的中位数 {train_median:.4f} 恒定预测 686 条测试样本；Pearson 无定义。")
    sheet.cell(14, 1, "各列使用同一基准预测；每格格式是 MAE / Pearson r。")
    sheet.cell(15, 1, "其余格先对每条测试样本的 3 个种子预测求平均，再计算 MAE 和 Pearson。")
    sheet.cell(16, 1, "原划分 1284/229/686；测试 7 种条件共用同一批样本和缺失掩码。")
    sheet.cell(17, 1, "完整训练配置、逐轮验证记录和独立预测在结果目录 cls_mean_7x7。")
    for row in range(12, 18):
        sheet.merge_cells(start_row=row, start_column=1, end_row=row, end_column=8)
        sheet.cell(row, 1).alignment = Alignment(vertical="center", wrap_text=True)
        sheet.row_dimensions[row].height = 25

    for title in ("微调BERT", "重新调整"):
        pending = workbook.create_sheet(title)
        pending.column_dimensions["A"].width = 65
        pending.cell(1, 1, "方案待确定；本页暂不填入旧实验结果。")

    output.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(output)
    (run / "ensemble_metrics.json").write_text(
        json.dumps({"method": "MAE and Pearson on mean prediction across seeds 11, 22, 33", "n_test": 686,
                    "baseline": {"method": "constant training-label median", "prediction": train_median,
                                 "mae": baseline["mae"], "pearson": baseline["pearson"]},
                    "results": table}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    np.savez_compressed(run / "ensemble_predictions.npz", **ensemble_arrays)
    bert_run = ROOT / "results/bert_finetune/last_layers_cls_4x7"
    if (bert_run / "test_predictions.npz").exists():
        from build_bert_group_excel import update_bert_sheet

        update_bert_sheet(bert_run, output)
    resplit_run = ROOT / "results/group_stratified/cls_full_median_matched_7x7"
    if (resplit_run / "test_predictions.npz").exists():
        from build_median_matched_excel import update_resplit_sheet

        update_resplit_sheet(resplit_run, output)
    print(f"Saved {output} and 7x7 ensemble metrics", flush=True)
    return table


if __name__ == "__main__":
    build_workbook()
