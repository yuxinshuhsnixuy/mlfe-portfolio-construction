"""Run the staged monthly study from the project root."""

import argparse
from io import StringIO
import logging
from pathlib import Path

from .config import EXPERIMENTS, load_config
from .data import data_quality, load_market
from .pipeline import output_directory, predict, prepare, tune, write_json
from .replay import replay
from .synthetic import demo_config, write_synthetic_handoff


def _add_output(parser):
    parser.add_argument("--out", type=Path, required=True, help="A new output directory.")


def _add_models(parser):
    parser.add_argument("--models", nargs="+", choices=tuple(EXPERIMENTS), default=["M1", "M2"])


def _args(argv=None):
    parser = argparse.ArgumentParser(prog="python -m portfolio_fe", description=__doc__)
    commands = parser.add_subparsers(required=True, dest="command")
    audit = commands.add_parser("audit", help="Validate the handoff schemas and record coverage.")
    organize = commands.add_parser("prepare", help="Prepare the shared features, labels and calendar.")
    for command in (audit, organize):
        command.add_argument("--data-dir", type=Path, default=Path("handoff_xinshu/data"))
        _add_output(command)
    organize.add_argument("--config", type=Path, default=Path("configs/study.toml"))
    select = commands.add_parser("tune", help="Select parameters from the single validation fold.")
    _add_models(select)
    select.add_argument("--capture-raw-diagnostics", action="store_true",
                        help="Also save feature interpretation and training IC for M1, M2 and M5.")
    score = commands.add_parser("predict", help="Produce held-out forecasts for a synthetic fixture.")
    score.add_argument("--tuned", type=Path, required=True)
    score.add_argument("--annual", action="store_true", help="Also refit the eligible raw models each year.")
    backtest = commands.add_parser("replay", help="Evaluate real validation or synthetic forecasts.")
    backtest.add_argument("--predictions", type=Path, required=True)
    backtest.add_argument("--data-dir", type=Path, help="Location of the identical prepared handoff files.")
    backtest.add_argument("--cost-bps", nargs="+", type=float)
    backtest.add_argument("--rank-weight", action="store_true")
    backtest.add_argument("--settlements", type=Path, help="Reviewed settlement terms CSV.")
    backtest.add_argument("--successor-history", type=Path, help="Sourced supplemental security-day CSV.")
    backtest.add_argument("--require-verified-settlements", action="store_true",
                          help="Withhold NAV at payout events without reviewed settlement evidence.")
    backtest.add_argument("--validation-only", action="store_true",
                          help="Accept only saved validation forecasts.")
    for command in (select, score, backtest):
        command.add_argument("--prepared", type=Path, required=True)
        _add_output(command)
    demo = commands.add_parser("demo", help="Run all stages on deterministic synthetic inputs.")
    _add_output(demo)
    _add_models(demo)
    demo.add_argument("--annual", action="store_true")
    demo.add_argument("--rank-weight", action="store_true")
    args = parser.parse_args(argv)
    if hasattr(args, "models") and len(set(args.models)) != len(args.models):
        parser.error("Each model ID may be supplied only once.")
    return args


def _run(args):
    if args.command == "audit":
        report = data_quality(load_market(args.data_dir))
        with output_directory(args.out) as out:
            write_json(out / "data_quality.json", report)
    if args.command == "prepare":
        prepare(args.data_dir, args.out, load_config(args.config))
    if args.command == "tune":
        tune(args.prepared, args.out, args.models, capture_diagnostics=args.capture_raw_diagnostics)
    if args.command == "predict":
        predict(args.prepared, args.tuned, args.out, annual=args.annual)
    if args.command == "replay":
        replay(args.prepared, args.predictions, args.out, data_dir=args.data_dir,
               ranked=args.rank_weight, costs=args.cost_bps, settlements=args.settlements,
               successor_history=args.successor_history,
               require_verified_settlements=args.require_verified_settlements,
               validation_only=args.validation_only)
    if args.command == "demo":
        with output_directory(args.out) as demo:
            inputs, prepared = demo / "synthetic_handoff", demo / "prepared"
            tuned, forecasts = demo / "tuned", demo / "forecasts"
            config = demo_config()
            write_synthetic_handoff(inputs, config.seed)
            prepare(inputs, prepared, config, origin="synthetic", input_reference=args.out / "synthetic_handoff")
            tune(prepared, tuned, args.models)
            predict(prepared, tuned, forecasts, annual=args.annual)
            replay(prepared, forecasts, demo / "replay", ranked=args.rank_weight, data_dir=inputs)


def main(argv=None):
    args = _args(argv)
    log_format = "%(asctime)s %(levelname)s %(message)s"
    logging.basicConfig(format=log_format, level=logging.INFO)
    stream = StringIO()
    capture = logging.StreamHandler(stream)
    capture.setFormatter(logging.Formatter(log_format))
    logger = logging.getLogger()
    logger.addHandler(capture)
    try:
        _run(args)
        logging.info("Wrote %s", args.out)
        (args.out / "run.log").write_text(stream.getvalue(), encoding="utf-8")
    finally:
        logger.removeHandler(capture)


if __name__ == "__main__":
    main()
