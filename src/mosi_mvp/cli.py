from __future__ import annotations

import argparse
import json


def main():
    parser = argparse.ArgumentParser(description="Prepare or inspect the MOSI features used in the results workbook")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Pool and train-standardize MMSA features")
    prepare.add_argument("--input", default="data/raw/aligned_50.pkl")
    prepare.add_argument("--output", default="data/processed/gated_new/control")
    predict = commands.add_parser("predict", help="Infer a prepared dataset clip with an availability mask")
    predict.add_argument("--data", default="data/processed/gated_new/cls_text_original")
    predict.add_argument("--checkpoint", default="results/original_split_no_bert/cls_mean_7x7/checkpoints/gated_11.pt")
    predict.add_argument("--split", choices=["train", "valid", "test"], default="test")
    predict.add_argument("--index", type=int, default=0)
    predict.add_argument("--mask", nargs=3, type=int, choices=[0, 1], default=[1, 1, 1], metavar=("TEXT", "AUDIO", "VISION"))
    predict.add_argument("--features", help="External clip .npz with text/audio/vision arrays, pooled or (T,D); skips dataset demo")
    args = parser.parse_args()
    if args.command == "prepare":
        from .data import prepare_dataset
        print(json.dumps(prepare_dataset(args.input, args.output), indent=2, ensure_ascii=False))
    else:
        from .predict import predict_clip
        print(json.dumps(predict_clip(args.data, args.checkpoint, args.split, args.index, args.mask, args.features), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
