"""Command line: ``mammodensity predict|features|extract|train|evaluate``."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

from mammodensity.dataset import CLASS_LABELS, load_dataset, load_image
from mammodensity.evaluate import evaluate
from mammodensity.features import FeatureConfig, extract
from mammodensity.legacy import load_legacy
from mammodensity.model import DensityModel

IMAGES = Path("data/images")
NOTICE = "Academic study. Not a medical device and not for diagnosis."


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8", newline="\n")


def run_predict(args: argparse.Namespace) -> None:
    model = DensityModel.load(args.model)
    results = [(path, model.predict(load_image(path))) for path in args.images]
    if args.json:
        rows = [
            {
                "file": str(path),
                "class": p.label,
                "probabilities": dict(zip(CLASS_LABELS, p.probabilities.tolist(), strict=True)),
                "outOfRange": p.out_of_range,
            }
            for path, p in results
        ]
        print(json.dumps({"notice": NOTICE, "results": rows}, indent=2))
        return
    for path, p in results:
        shares = "  ".join(
            f"{c} {v:.0%}" for c, v in zip(CLASS_LABELS, p.probabilities, strict=True)
        )
        print(f"{path.name}: density {p.label}  ({shares})")
        if p.out_of_range:
            print(
                f"  warning: {len(p.out_of_range)} features fall outside the training range, "
                "so this answer means little"
            )
    print(NOTICE)


def run_features(args: argparse.Namespace) -> None:
    config = FeatureConfig()
    for name, value in zip(config.names, extract(load_image(args.image), config), strict=True):
        print(f"{name:24} {value:.6f}")


def run_extract(args: argparse.Namespace) -> None:
    config = FeatureConfig()
    data = load_dataset(args.data, config)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["file", "exam", "view", "density", *config.names])
        for sample, row in zip(data.samples, data.features, strict=True):
            writer.writerow(
                [sample.path.name, sample.exam, sample.view, sample.density, *row.tolist()]
            )
    print(f"{len(data.samples)} rows written to {args.out}")


def run_train(args: argparse.Namespace) -> None:
    config = FeatureConfig()
    model = DensityModel.train(load_dataset(args.data, config), config)
    for path in args.out:
        write_json(path, model.to_json())
    print(f"alpha={model.alpha:g}; written to {', '.join(map(str, args.out))}")


def run_evaluate(args: argparse.Namespace) -> None:
    config = FeatureConfig()
    report = evaluate(
        load_dataset(args.data, config),
        config,
        load_legacy(args.legacy),
        repeats=args.repeats,
        splits=args.splits,
        jobs=args.jobs,
    )
    write_json(args.out, report)
    for name in ("legacy", "current"):
        low, high = report[name]["accuracyInterval"]
        print(f"{name:8} accuracy {report[name]['accuracy']:.1%}  (95% {low:.1%} to {high:.1%})")
    print(f"full report in {args.out}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mammodensity", description=NOTICE)
    commands = parser.add_subparsers(required=True)

    predict = commands.add_parser("predict", help="classify 128x128 patches")
    predict.add_argument("images", nargs="+", type=Path)
    predict.add_argument("--model", type=Path, help="model JSON (default: the shipped one)")
    predict.add_argument("--json", action="store_true")
    predict.set_defaults(run=run_predict)

    features = commands.add_parser("features", help="print the descriptors of one image")
    features.add_argument("image", type=Path)
    features.set_defaults(run=run_features)

    table = commands.add_parser("extract", help="write the feature table of the dataset as CSV")
    table.add_argument("--data", type=Path, default=IMAGES)
    table.add_argument("--out", type=Path, default=Path("out/features.csv"))
    table.set_defaults(run=run_extract)

    train = commands.add_parser("train", help="fit on every patch and export the model as JSON")
    train.add_argument("--data", type=Path, default=IMAGES)
    train.add_argument(
        "--out",
        type=Path,
        nargs="+",
        default=[Path("src/mammodensity/model.json"), Path("web/data/model.json")],
    )
    train.set_defaults(run=run_train)

    study = commands.add_parser("evaluate", help="cross-validate and write the report")
    study.add_argument("--data", type=Path, default=IMAGES)
    study.add_argument("--legacy", type=Path, default=Path("data/legacy_features.csv"))
    study.add_argument("--out", type=Path, default=Path("web/data/evaluation.json"))
    study.add_argument("--repeats", type=int, default=10)
    study.add_argument("--splits", type=int, default=1000)
    study.add_argument("--jobs", type=int, default=1, help="repeats to run at the same time")
    study.set_defaults(run=run_evaluate)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        args.run(args)
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0
