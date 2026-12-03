"""Offline evaluation driver (PLAN section 10): [OFFLINE] evidence only.

Runs baselines and both rankers under grouped cross-validation, sweeps τ,
optionally does leave-one-benchmark-out, and writes a reproducible report to
eval/reports/ (JSON + Markdown). Re-running with the same arguments gives
identical numbers: hash-folded splits, fixed seeds, deterministic LightGBM.

Usage:
    python -m eval.offline_eval [--source PATH|URL] [--cache-dir DIR]
        [--folds 5] [--thresholds 0.5,0.7,0.9] [--costs 1,3,12,45]
        [--lobo] [--save-model eval/reports/ranker.pkl] [--out eval/reports]

Nothing here is [LIVE] or [REAL-USERS]: PLAN section 15 labels apply to any
number copied out of the report.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from eval.baselines import all_baselines
from eval.datasets import load_dataset
from eval.features import features_for_record
from eval.metrics import DEFAULT_TIER_COSTS, route_metrics
from eval.ranker import TrainedRanker, save_ranker_artifact, train_ranker
from eval.splits import N_FOLDS, grouped_folds


def _costs(spec: str) -> dict[int, float]:
    values = [float(x) for x in spec.split(",")]
    if len(values) != 4 or any(v <= 0 for v in values):
        raise argparse.ArgumentTypeError("--costs takes 4 positive numbers (tiers 0-3)")
    return dict(enumerate(values))


def _thresholds(spec: str) -> tuple[float, ...]:
    taus = tuple(sorted(float(t) for t in spec.split(",")))
    if not taus or any(t <= 0 or t > 1 for t in taus):
        raise argparse.ArgumentTypeError("--thresholds takes a comma-separated list in (0, 1]")
    return taus


def build_features(records: list[Any]) -> tuple[dict[int, dict[str, Any]], dict[int, int]]:
    """Precompute the live feature snapshot and label per row; both reused everywhere."""
    features: dict[int, dict[str, Any]] = {}
    labels: dict[int, int] = {}
    for index, record in enumerate(records):
        feats = features_for_record(record)
        feats.pop("benchmark", None)  # not a model feature
        features[index] = feats
        labels[index] = record.tier
    return features, labels


def evaluate_policy(
    name: str,
    chosen: list[int],
    labels: list[int],
    costs: dict[int, float],
    **extra: Any,
) -> dict[str, Any]:
    return route_metrics(labels, chosen, name, costs=costs, **extra).as_dict()


def tau_sweep(ranker: TrainedRanker, rows: list[int], feats: dict[int, dict[str, Any]]) -> dict[float, list[int]]:
    """One pass of sufficiency probabilities, then the τ rule at every threshold."""
    probs_by_row = {row: ranker.probabilities(feats[row]) for row in rows}
    out: dict[float, list[int]] = {}
    for threshold in TAUS:
        chosen = []
        for row in rows:
            probs = probs_by_row[row]
            tier = len(probs) - 1
            for t in range(len(probs)):
                if sum(probs[: t + 1]) >= threshold:
                    tier = t
                    break
            chosen.append(tier)
        out[threshold] = chosen
    return out


TAUS: tuple[float, ...] = (0.7,)
RANKER_SETS: dict[str, str] = {"step": "step-aware-ranker", "prompt": "prompt-only-ranker"}


def cross_validate(
    records: list[Any],
    folds: dict[int, list[int]],
    feats: dict[int, dict[str, Any]],
    labels: dict[int, int],
    costs: dict[int, float],
) -> dict[str, Any]:
    """Grouped CV: train on all other folds, predict the held-out fold."""
    n = len(records)
    pooled_labels = [labels[i] for i in range(n)]
    results: dict[str, Any] = {}

    # Baselines: no training, route every row once with their fixed behaviour.
    for baseline in all_baselines():
        chosen_all = [baseline.route(i, feats[i]) for i in range(n)]
        results[baseline.name] = evaluate_policy(baseline.name, chosen_all, pooled_labels, costs)

    # Rankers: per-fold training; the τ sweep applies only to held-out rows.
    for feature_set, name in RANKER_SETS.items():
        by_tau: dict[float, list[int | None]] = {t: [None] * n for t in TAUS}
        for fold, test_rows in folds.items():
            train_rows = [i for f, rows in folds.items() if f != fold for i in rows]
            ranker = train_ranker(train_rows, feats, labels, feature_set=feature_set, threshold=0.0)
            swept = tau_sweep(ranker, test_rows, feats)
            for threshold, chosen in swept.items():
                for offset, row in enumerate(test_rows):
                    by_tau[threshold][row] = chosen[offset]
        for threshold in TAUS:
            chosen_all = by_tau[threshold]
            if any(c is None for c in chosen_all):
                raise RuntimeError("internal error: a row was never scored in CV")
            results[f"{name}@τ={threshold:g}"] = evaluate_policy(
                name, chosen_all, pooled_labels, costs, tau=threshold
            )
    return results


def leave_one_benchmark_out(
    records: list[Any],
    feats: dict[int, dict[str, Any]],
    labels: dict[int, int],
    costs: dict[int, float],
) -> dict[str, Any]:
    """Train on every other source, test on the held-out source (step ranker)."""
    out: dict[str, Any] = {}
    for held in sorted({r.benchmark for r in records}):
        test_rows = [i for i, r in enumerate(records) if r.benchmark == held]
        train_rows = [i for i, r in enumerate(records) if r.benchmark != held]
        ranker = train_ranker(train_rows, feats, labels, feature_set="step", threshold=0.0)
        chosen = [tau_sweep(ranker, test_rows, feats)[t] for t in (TAUS[-1],)][0]
        out[held] = evaluate_policy(
            "step-aware-ranker",
            chosen,
            [labels[i] for i in test_rows],
            costs,
            tau=TAUS[-1],
        )
    return out


def main(argv: list[str] | None = None) -> None:
    global TAUS
    parser = argparse.ArgumentParser(description="Offline routing evaluation ([OFFLINE] claims only)")
    parser.add_argument("--source", default=None, help="local path or URL; default = the HF copy")
    parser.add_argument("--cache-dir", default=None, help="dataset cache (default ~/.cache/allm-router/eval)")
    parser.add_argument("--folds", type=int, default=N_FOLDS)
    parser.add_argument("--seed", type=int, default=0, metavar="N")
    parser.add_argument("--thresholds", type=_thresholds, default=(0.5, 0.7, 0.9), help="τ grid, CSV")
    parser.add_argument("--costs", type=_costs, default=DEFAULT_TIER_COSTS, help="tier costs 0-3 as CSV")
    parser.add_argument("--lobo", action="store_true", help="also run leave-one-benchmark-out")
    parser.add_argument("--save-model", default=None, help="also save the trained step artifact (full data)")
    parser.add_argument("--out", default="eval/reports")
    args = parser.parse_args(argv)
    taus = args.thresholds

    TAUS = taus
    records = load_dataset("twinrouterbench", source=args.source, cache_dir=args.cache_dir)
    feats, labels = build_features(records)
    folds = grouped_folds([r.trajectory_id for r in records], n_folds=args.folds)

    results = cross_validate(records, folds, feats, labels, args.costs)
    report: dict[str, Any] = {
        "dataset": "twinrouterbench-static",
        "n_records": len(records),
        "n_trajectories": len({r.trajectory_id for r in records}),
        "folds": args.folds,
        "seed": args.seed,
        "thresholds": list(taus),
        "tier_costs": args.costs,
        "claim_label": "OFFLINE",
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "results": results,
    }
    if args.lobo:
        report["leave_one_benchmark_out"] = leave_one_benchmark_out(records, feats, labels, args.costs)

    if args.save_model:
        mid_tau = taus[len(taus) // 2]
        ranker = train_ranker(list(range(len(records))), feats, labels, feature_set="step", threshold=mid_tau)
        save_ranker_artifact(args.save_model, ranker, training_config={"seed": args.seed, "folds": args.folds, "threshold": mid_tau})
        report["model_path"] = str(args.save_model)
        report["model_threshold"] = mid_tau

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    (out_dir / "report.md").write_text(render_markdown(report))
    print(f"wrote {out_dir / 'report.json'} and {out_dir / 'report.md'}")


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        f"# Offline routing report [{report['claim_label']}]",
        "",
        f"Dataset: {report['dataset']} — {report['n_records']} steps in "
        f"{report['n_trajectories']} trajectories, {report['folds']}-fold grouped CV",
        f"(no trajectory in both train and test). Costs per tier: {report['tier_costs']}.",
        "",
        "| policy | accuracy | under-routing | over-routing | avg cost | savings vs always-frontier |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for name, row in report["results"].items():
        lines.append(
            f"| {name} | {row['accuracy']:.3f} | {row['under_rate']:.3f} | {row['over_rate']:.3f} "
            f"| {row['avg_cost']:.2f} | {row['savings_vs_frontier']:+.3f} |"
        )
    lines += [
        "",
        "Under-routing must be read *next to* savings: a router can look cheap",
        "by quietly picking weak models (PLAN section 10).",
        "",
    ]
    if "leave_one_benchmark_out" in report:
        lines += ["## Leave-one-benchmark-out (step-aware ranker)", ""]
        for source, row in report["leave_one_benchmark_out"].items():
            lines.append(
                f"- {source}: accuracy {row['accuracy']:.3f}, under {row['under_rate']:.3f}, "
                f"savings {row['savings_vs_frontier']:+.3f} (τ={row.get('tau', TAUS[-1]):g})"
            )
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
