-- Decision log (PLAN section 5). No prompt text is stored by default.
CREATE TABLE IF NOT EXISTS decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,             -- ISO-8601 UTC when the decision was made
    session_id TEXT,
    step_index INTEGER,                  -- requests since the last model switch (Phase 2)
    api_format TEXT NOT NULL,            -- 'openai' | 'anthropic'
    chosen_model TEXT NOT NULL,
    tier TEXT NOT NULL,
    source TEXT NOT NULL,                -- privacy | sticky | rules | ranker | bandit | fallback
    reason TEXT NOT NULL,
    confidence REAL,
    features_json TEXT NOT NULL,         -- snapshot used, so the decision can be replayed
    privacy_hit INTEGER NOT NULL DEFAULT 0,
    prompt_tokens INTEGER,               -- filled in after the completion returns
    completion_tokens INTEGER,
    estimated_cost REAL,
    latency_ms REAL,
    error TEXT
);

-- Outcome rows arrive with Phase 4 (outcomes/signals).
CREATE TABLE IF NOT EXISTS outcomes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    decision_id INTEGER NOT NULL REFERENCES decisions(id),
    signal TEXT NOT NULL,
    value REAL,
    timestamp TEXT NOT NULL
);
