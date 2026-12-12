CREATE TABLE IF NOT EXISTS eval_runs (
    id            TEXT PRIMARY KEY,
    name          TEXT NOT NULL,
    agent_config  JSONB NOT NULL,
    tasks         JSONB NOT NULL,
    num_trials    INTEGER NOT NULL,
    concurrency   INTEGER NOT NULL,
    status        TEXT NOT NULL,
    error_message TEXT,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    completed_at  TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS trials (
    id                  TEXT PRIMARY KEY,
    run_id              TEXT NOT NULL REFERENCES eval_runs(id) ON DELETE CASCADE,
    task_id             TEXT NOT NULL,
    task_name           TEXT NOT NULL,
    trial_number        INTEGER NOT NULL,
    status              TEXT NOT NULL,
    final_output        TEXT NOT NULL DEFAULT '',
    total_input_tokens  INTEGER NOT NULL DEFAULT 0,
    total_output_tokens INTEGER NOT NULL DEFAULT 0,
    total_cost_usd      DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    latency_ms          DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    timed_out           BOOLEAN NOT NULL DEFAULT FALSE,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_trials_run_id ON trials (run_id, task_id, trial_number);

CREATE TABLE IF NOT EXISTS trajectory_steps (
    id            BIGSERIAL PRIMARY KEY,
    trial_id      TEXT NOT NULL REFERENCES trials(id) ON DELETE CASCADE,
    step_index    INTEGER NOT NULL,
    role          TEXT NOT NULL,
    content       TEXT NOT NULL DEFAULT '',
    tool_name     TEXT,
    tool_args     JSONB,
    raw_tool_args TEXT,
    tool_result   JSONB,
    error         TEXT,
    error_type    TEXT,
    input_tokens  INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    latency_ms    DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    cost_usd      DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_trajectory_steps_trial ON trajectory_steps (trial_id, step_index ASC);

CREATE TABLE IF NOT EXISTS failure_classifications (
    trial_id        TEXT PRIMARY KEY REFERENCES trials(id) ON DELETE CASCADE,
    stage           TEXT NOT NULL,
    category        TEXT NOT NULL,
    confidence      DOUBLE PRECISION NOT NULL,
    root_cause_step INTEGER,
    explanation     TEXT NOT NULL,
    suggested_fix   TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_failure_category ON failure_classifications (category);
