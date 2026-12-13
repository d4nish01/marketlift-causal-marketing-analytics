"""MarketLift pipeline entry point.

Stages are independent and idempotent so each one can be re-run and committed on
its own:

    python -m marketlift.pipeline --stage all
    python -m marketlift.pipeline --stage ingest,sql,eda,stats
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from marketlift.config import Settings

STAGES = ["ingest", "sql", "eda", "stats", "predictive", "uplift", "policy", "reports", "excel"]


def _log(msg: str) -> None:
    print(f"[marketlift] {msg}", flush=True)


def stage_ingest(settings: Settings):
    from marketlift.data.ingest import build_processed
    df, summary = build_processed(settings)
    _log(f"ingest: {summary['rows']:,} rows, arms={summary['arm_counts']}, "
         f"splits={summary['split_counts']}")
    return df


def stage_sql(settings: Settings):
    from marketlift.db import AnalyticsDB
    db = AnalyticsDB(settings)
    scripts = db.build()
    exports = {
        "arm_readout": "SELECT * FROM analytics.experiment_readout",
        "segment_performance": "SELECT * FROM analytics.segment_performance",
        "segment_treatment_effects": "SELECT * FROM analytics.segment_treatment_effects",
        "customer_value_scores": "SELECT * FROM analytics.customer_value_scores",
        "revenue_concentration": "SELECT * FROM analytics.revenue_concentration",
    }
    for name, sql in exports.items():
        db.export(sql, name)
    db.close()
    _log(f"sql: executed {scripts}")
    return scripts


def stage_eda(settings: Settings):
    from marketlift.data.ingest import load_processed
    from marketlift.reporting import eda
    out = eda.run(load_processed(settings), settings)
    _log(f"eda: {len(out['figures'])} figures, {len(out['tables'])} tables")
    return out


def stage_stats(settings: Settings):
    from marketlift.data.ingest import load_processed
    from marketlift.stats import run as stats_run
    res = stats_run.run(load_processed(settings), settings)
    eff = [r for r in res["arm_effects"] if r["arm"] == "mens_email" and r["outcome"] == "conversion"][0]
    _log(f"stats: mens conversion effect {eff['abs_diff']:.4%} (p={eff['p_value']:.2e})")
    return res


def stage_predictive(settings: Settings, models=None):
    from marketlift.models import predictive
    return predictive.run(settings, models=models)


def stage_uplift(settings: Settings, models=None):
    from marketlift.models import uplift
    return uplift.run(settings, models=models)


def stage_policy(settings: Settings):
    from marketlift.optimization import policy
    return policy.run(settings)


def stage_reports(settings: Settings):
    from marketlift.reporting import assemble
    return assemble.run(settings)


def stage_excel(settings: Settings):
    import sys
    sys.path.insert(0, str(settings.paths.resolve("excel")))
    import build_workbook
    return build_workbook.build(settings)


RUNNERS = {
    "ingest": stage_ingest,
    "sql": stage_sql,
    "eda": stage_eda,
    "stats": stage_stats,
    "predictive": stage_predictive,
    "uplift": stage_uplift,
    "policy": stage_policy,
    "reports": stage_reports,
    "excel": stage_excel,
}


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the MarketLift pipeline")
    ap.add_argument("--stage", default="all", help="comma-separated stages or 'all'")
    ap.add_argument("--config", default=None)
    ap.add_argument("--models", default=None,
                    help="comma-separated model families for a checkpointed stage")
    args = ap.parse_args()

    settings = Settings.load(args.config)
    stages = STAGES if args.stage == "all" else [s.strip() for s in args.stage.split(",")]
    unknown = [s for s in stages if s not in RUNNERS]
    if unknown:
        raise SystemExit(f"unknown stages: {unknown}; valid: {STAGES}")

    timings = {}
    for stage in stages:
        t0 = time.time()
        if stage in ("predictive", "uplift") and args.models:
            RUNNERS[stage](settings, models=[m.strip() for m in args.models.split(",")])
        else:
            RUNNERS[stage](settings)
        timings[stage] = round(time.time() - t0, 2)
        _log(f"{stage} finished in {timings[stage]}s")

    art = settings.paths.resolve(settings.paths.artifacts_dir)
    art.mkdir(parents=True, exist_ok=True)
    prev = {}
    if (art / "stage_timings.json").exists():
        prev = json.loads((art / "stage_timings.json").read_text())
    prev.update(timings)
    (art / "stage_timings.json").write_text(json.dumps(prev, indent=2))


if __name__ == "__main__":
    main()
