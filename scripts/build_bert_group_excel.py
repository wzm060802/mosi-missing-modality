"""Fill the BERT sheet with MAE/Pearson on three-seed averaged predictions."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font, PatternFill


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mosi_mvp.evaluation import make_conditions, metrics  # noqa: E402


RUN = ROOT / "results/bert_finetune/last_layers_cls_4x7"
FIRST = ROOT / "results/original_split_no_bert/cls_mean_7x7"
BOOK = ROOT / "results/实验结果总表.xlsx"
ROWS = ((1, "gated", "BERT 微调最后 1 层 · gated"),
        (1, "text", "BERT 微调最后 1 层 · 纯文本"),
        (2, "gated", "BERT 微调最后 2 层 · gated"),
        (2, "text", "BERT 微调最后 2 层 · 纯文本"))
CONDITIONS = ("complete", "missing_text", "missing_audio", "missing_vision",
              "random_0.1", "random_0.3", "random_0.5")


def update_bert_sheet(run: Path = RUN, output: Path = BOOK) -> dict:
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    assert config["seeds"] == [11, 22, 33]
    assert set(config["depths"]) == {1, 2}
    assert set(config["models"]) == {"gated", "text"}
    assert config["selection"] == "full-modality validation MAE"
    training = json.loads((run / "training.json").read_text(encoding="utf-8"))
    assert len(training) == 12
    assert {(row["depth"], row["model"], row["seed"]) for row in training} == {
        (depth, name, seed) for depth, name, _ in ROWS for seed in config["seeds"]
    }
    with np.load(FIRST / "test_masks.npz", allow_pickle=False) as first_masks, np.load(
        run / "test_masks.npz", allow_pickle=False
    ) as bert_masks:
        expected = make_conditions(686, 2026, (0.1, 0.3, 0.5))
        assert set(bert_masks.files) == {"id", *CONDITIONS}
        for condition in CONDITIONS:
            np.testing.assert_array_equal(bert_masks[condition], expected[condition])
            np.testing.assert_array_equal(bert_masks[condition], first_masks[condition])
        np.testing.assert_array_equal(bert_masks["id"], first_masks["id"])
    with np.load(ROOT / "data/processed/gated_new/cls_text_original/pooled_features.npz", allow_pickle=False) as prepared:
        assert len(prepared["train_y"]) == 1284
        train_median = float(np.median(prepared["train_y"]))
    results = {}
    ensemble_arrays = {}
    with np.load(run / "test_predictions.npz", allow_pickle=False) as archive:
        assert set(archive.files) == {"id", "y", *(f"bert_last{depth}_{name}__{seed}__{condition}"
            for depth, name, _ in ROWS for seed in config["seeds"] for condition in CONDITIONS)}
        target = archive["y"]
        assert target.shape == (686,)
        ensemble_arrays.update(id=archive["id"], y=target)
        baseline_pred = np.full(686, train_median, dtype=np.float32)
        baseline = metrics(target, baseline_pred)
        assert baseline["pearson"] is None
        ensemble_arrays["train_median"] = baseline_pred
        for depth, name, _ in ROWS:
            key = f"bert_last{depth}_{name}"
            results[key] = {}
            for condition in CONDITIONS:
                predictions = np.stack([archive[f"{key}__{seed}__{condition}"] for seed in config["seeds"]])
                assert predictions.shape == (3, 686)
                averaged = predictions.mean(axis=0)
                score = metrics(target, averaged)
                ensemble_arrays[f"{key}__{condition}"] = averaged
                if name == "text" and condition == "missing_text":
                    assert score["pearson"] is None
                    assert abs(score["mae"] - baseline["mae"]) < 1e-5
                    results[key][condition] = {"mae": None, "pearson": None, "reason": "only input absent; see training-median baseline"}
                else:
                    results[key][condition] = {"mae": score["mae"], "pearson": score["pearson"]}

    workbook = load_workbook(output)
    assert "原划分·无BERT" in workbook.sheetnames
    assert "微调BERT" in workbook.sheetnames
    first_sheet = workbook["原划分·无BERT"]
    sheet = workbook["微调BERT"]
    for merged in list(sheet.merged_cells.ranges):
        sheet.unmerge_cells(str(merged))
    sheet.delete_rows(1, sheet.max_row)
    sheet.sheet_view.showGridLines = False
    sheet.freeze_panes = "B2"
    sheet.column_dimensions["A"].width = 34
    sheet.cell(1, 1, "模型 / 测试条件")
    for col, condition in enumerate(CONDITIONS, 2):
        assert first_sheet.cell(1, col).value is not None
        sheet.cell(1, col, first_sheet.cell(1, col).value)
        sheet.column_dimensions[chr(ord("A") + col - 1)].width = 21
    for row, (depth, name, label) in enumerate(ROWS, 2):
        sheet.cell(row, 1, label)
        key = f"bert_last{depth}_{name}"
        for col, condition in enumerate(CONDITIONS, 2):
            score = results[key][condition]
            if name == "text" and condition == "missing_text":
                value = "—"
            else:
                pearson = "—" if score["pearson"] is None else f"{score['pearson']:.4f}"
                value = f"{score['mae']:.4f} / {pearson}"
            sheet.cell(row, col, value)
    sheet.cell(7, 1, "训练中位数基准")
    for col in range(2, 9):
        sheet.cell(7, col, f"{baseline['mae']:.4f} / —")
    sheet.cell(9, 1, "每格先对同一样本的 3 个种子预测取平均，再计算 MAE / Pearson r。")
    sheet.cell(10, 1, "纯文本缺文本格以“—”表示；对应回退预测是训练标签中位数，基准单列在下方。")
    sheet.cell(11, 1, f"基准：训练集 1284 条标签中位数 {train_median:.4f}，恒定预测 686 条测试样本；Pearson 无定义。")
    sheet.cell(12, 1, "原始划分 1284/229/686；七种测试掩码与第一组完全相同；按全模态验证 MAE 选 epoch。")
    sheet.cell(13, 1, "BERT 仅微调输出端最后 1/2 层；其余 BERT 层冻结；gated 训练随机丢模态后以 0.5 概率全恢复。")
    sheet.cell(14, 1, "训练配置、逐轮记录、权重与独立预测保存在 bert_finetune/last_layers_cls_4x7。")
    for row in range(9, 15):
        sheet.merge_cells(start_row=row, start_column=1, end_row=row, end_column=8)
        sheet.cell(row, 1).alignment = Alignment(vertical="center", wrap_text=True)
        sheet.row_dimensions[row].height = 25
    for row in range(1, 8):
        sheet.row_dimensions[row].height = 30
    for row in sheet.iter_rows(min_row=1, max_row=7, max_col=8):
        for cell in row:
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            if cell.row in {1, 7} or cell.column == 1:
                cell.fill = PatternFill("solid", fgColor="E3F2DC" if cell.row == 7 else "DCEAF6")
                cell.font = Font(bold=True, color="1A365D")
    workbook.save(output)
    np.savez_compressed(run / "ensemble_predictions.npz", **ensemble_arrays)
    writeout = {"method": "MAE and Pearson on mean prediction across seeds 11, 22, 33",
                "n_test": 686, "baseline": {"method": "constant training-label median",
                "prediction": train_median, "mae": baseline["mae"], "pearson": baseline["pearson"]},
                "results": results}
    (run / "ensemble_metrics.json").write_text(json.dumps(writeout, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Updated {output} BERT sheet and 4x7 ensemble metrics", flush=True)
    return results


if __name__ == "__main__":
    update_bert_sheet()
