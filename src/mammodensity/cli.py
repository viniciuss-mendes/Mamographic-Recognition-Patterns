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
from mammodensity.model import NOTICE, DensityModel, TrainedModels
from mammodensity.uncertainty import CONFIDENCE

IMAGES = Path("data/images")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8", newline="\n")


def run_predict(args: argparse.Namespace) -> None:
    model = DensityModel.load(args.model)
    cases = [args.images] if args.exam else [[path] for path in args.images]
    results = [(case, model.predict(*map(load_image, case))) for case in cases]
    if args.json:
        rows = [
            {
                "files": [str(path) for path in case],
                "class": p.label,
                "plausible": p.plausible,
                "probabilities": dict(zip(CLASS_LABELS, p.probabilities.tolist(), strict=True)),
                "outOfRange": p.out_of_range,
            }
            for case, p in results
        ]
        print(json.dumps({"notice": NOTICE, "results": rows}, indent=2))
        return
    for case, p in results:
        shares = "  ".join(
            f"{c} {v:.0%}" for c, v in zip(CLASS_LABELS, p.probabilities, strict=True)
        )
        print(f"{', '.join(path.name for path in case)}: density {p.label}  ({shares})")
        print(f"  plausible with {CONFIDENCE:.0%} confidence: {' or '.join(p.plausible)}")
        if p.out_of_range:
            print(
                f"  warning: {len(p.out_of_range)} measures fall outside the training range, "
                "so this answer means little"
            )
    print(NOTICE)


def run_features(args: argparse.Namespace) -> None:
    config = FeatureConfig()
    for name, value in zip(config.names, extract(load_image(args.image), config), strict=True):
        print(f"{name:24} {value:.6f}")


def run_extract(args: argparse.Namespace) -> None:
    config = FeatureConfig()
    data = load_dataset(args.data, config, args.jobs)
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
    models = TrainedModels.train(load_dataset(args.data, config, args.jobs), config)
    write_json(args.out, models.final.to_json())
    write_json(args.site, models.to_json())
    print(f"alpha={models.final.alpha:g}; written to {args.out} and {args.site}")


def run_evaluate(args: argparse.Namespace) -> None:
    config = FeatureConfig()
    report = evaluate(
        load_dataset(args.data, config, args.jobs),
        config,
        load_legacy(args.legacy),
        repeats=args.repeats,
        splits=args.splits,
        jobs=args.jobs,
    )
    write_json(args.out, report)
    rows = (("original, patches", "legacy"), ("now, patches", "current"))
    for title, name in rows:
        print(f"{title:18} {report[name]['accuracy']:.1%}")
    print(f"{'now, exams':18} {report['current']['perExam']['accuracy']:.1%}")
    print(f"full report in {args.out}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mammodensity", description=NOTICE)
    commands = parser.add_subparsers(required=True)

    predict = commands.add_parser("predict", help="classify 128x128 patches")
    predict.add_argument("images", nargs="+", type=Path)
    predict.add_argument("--model", type=Path, help="model JSON (default: the shipped one)")
    predict.add_argument("--exam", action="store_true", help="1 to 4 views, one answer")
    predict.add_argument("--json", action="store_true")
    predict.set_defaults(run=run_predict)

    features = commands.add_parser("features", help="print the descriptors of one image")
    features.add_argument("image", type=Path)
    features.set_defaults(run=run_features)

    table = commands.add_parser("extract", help="write the feature table of the dataset as CSV")
    table.add_argument("--out", type=Path, default=Path("out/features.csv"))
    table.set_defaults(run=run_extract)

    train = commands.add_parser("train", help="fit on every patch and export the model as JSON")
    train.add_argument("--out", type=Path, default=Path("src/mammodensity/model.json"))
    train.add_argument("--site", type=Path, default=Path("web/data/models.json"))
    train.set_defaults(run=run_train)

    study = commands.add_parser("evaluate", help="cross-validate and write the report")
    study.add_argument("--legacy", type=Path, default=Path("data/legacy_features.csv"))
    study.add_argument("--out", type=Path, default=Path("web/data/evaluation.json"))
    study.add_argument("--repeats", type=int, default=10)
    study.add_argument("--splits", type=int, default=1000)
    study.set_defaults(run=run_evaluate)

    for command in (table, train, study):
        command.add_argument("--data", type=Path, default=IMAGES)
        command.add_argument("--jobs", type=int, default=1, help="processes to use")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        args.run(args)
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0
