# eval/reports/

Generated evaluation reports (`report.json`, `report.md`) and the optional
trained ranker artifact (`ranker.pkl`) land here when you run:

    python -m eval.offline_eval

Everything in this directory is **generated output**, not source: numbers carry
the `[OFFLINE]` claim label (PLAN section 15) and datasets are cached outside
the repo (`~/.cache/allm-router/eval`, override with `$ROUTER_EVAL_CACHE`).
