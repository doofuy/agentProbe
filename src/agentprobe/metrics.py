from __future__ import annotations

import math

from agentprobe.models import EvalRun, RunComparison, RunMetrics, TrialResult


def pass_at_k_power(n: int, c: int, k: int) -> float:
    """Unbiased estimator for pass^k reliability: C(c, k) / C(n, k).
    Measures the probability that all k sampled trials succeed on a task.
    """
    if k <= 0 or n <= 0 or c < k or n < k:
        return 0.0
    return math.comb(c, k) / math.comb(n, k)


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 3)
    idx = (pct / 100.0) * (len(ordered) - 1)
    low = math.floor(idx)
    high = math.ceil(idx)
    if low == high:
        return round(ordered[low], 3)
    frac = idx - low
    return round(ordered[low] * (1.0 - frac) + ordered[high] * frac, 3)


def compute_run_metrics(run: EvalRun, trials: list[TrialResult]) -> RunMetrics:
    by_task: dict[str, list[TrialResult]] = {}
    for t in trials:
        by_task.setdefault(t.task_id, []).append(t)

    total_trials = len(trials)
    passed_trials = sum(1 for t in trials if t.status == "passed")
    failed_trials = total_trials - passed_trials
    success_rate = round((passed_trials / total_trials) if total_trials > 0 else 0.0, 4)

    max_k = max((len(v) for v in by_task.values()), default=run.num_trials)
    pass_k_map: dict[str, float] = {}
    for k in range(1, min(max_k, 10) + 1):
        if by_task:
            scores = [
                pass_at_k_power(len(tlist), sum(1 for x in tlist if x.status == "passed"), k)
                for tlist in by_task.values()
            ]
            pass_k_map[f"pass^{k}"] = round(sum(scores) / len(scores), 4)
        else:
            pass_k_map[f"pass^{k}"] = 0.0

    latencies = [t.latency_ms for t in trials]
    total_in = sum(t.total_input_tokens for t in trials)
    total_out = sum(t.total_output_tokens for t in trials)
    total_cost = round(sum(t.total_cost_usd for t in trials), 8)
    avg_cost = round((total_cost / total_trials) if total_trials > 0 else 0.0, 8)

    failure_dist: dict[str, int] = {}
    for t in trials:
        if t.failure is not None:
            cat = t.failure.category.value
            failure_dist[cat] = failure_dist.get(cat, 0) + 1

    return RunMetrics(
        run_id=run.id,
        run_name=run.name,
        total_tasks=len(run.tasks) or len(by_task),
        total_trials=total_trials,
        passed_trials=passed_trials,
        failed_trials=failed_trials,
        task_success_rate=success_rate,
        pass_k_reliability=pass_k_map,
        p50_latency_ms=percentile(latencies, 50.0),
        p95_latency_ms=percentile(latencies, 95.0),
        total_input_tokens=total_in,
        total_output_tokens=total_out,
        total_cost_usd=total_cost,
        avg_cost_per_trial_usd=avg_cost,
        failure_distribution=failure_dist,
    )


def compare_runs(
    baseline_run: EvalRun,
    baseline_trials: list[TrialResult],
    candidate_run: EvalRun,
    candidate_trials: list[TrialResult],
    k: int = 1,
) -> RunComparison:
    base_metrics = compute_run_metrics(baseline_run, baseline_trials)
    cand_metrics = compute_run_metrics(candidate_run, candidate_trials)

    k_key = f"pass^{k}"
    base_pk = base_metrics.pass_k_reliability.get(k_key, base_metrics.task_success_rate)
    cand_pk = cand_metrics.pass_k_reliability.get(k_key, cand_metrics.task_success_rate)

    all_cats = set(base_metrics.failure_distribution) | set(cand_metrics.failure_distribution)
    failure_delta = {
        cat: cand_metrics.failure_distribution.get(cat, 0) - base_metrics.failure_distribution.get(cat, 0)
        for cat in sorted(all_cats)
    }

    def _task_rates(trials: list[TrialResult]) -> dict[str, float]:
        grouped: dict[str, list[TrialResult]] = {}
        for tr in trials:
            grouped.setdefault(tr.task_name, []).append(tr)
        return {
            name: sum(1 for x in items if x.status == "passed") / len(items)
            for name, items in grouped.items()
        }

    base_rates = _task_rates(baseline_trials)
    cand_rates = _task_rates(candidate_trials)

    regressed: list[str] = []
    improved: list[str] = []
    for task_name in sorted(set(base_rates) & set(cand_rates)):
        if cand_rates[task_name] < base_rates[task_name]:
            regressed.append(task_name)
        elif cand_rates[task_name] > base_rates[task_name]:
            improved.append(task_name)

    regression_detected = (cand_metrics.task_success_rate < base_metrics.task_success_rate) or len(regressed) > 0

    return RunComparison(
        baseline_run_id=baseline_run.id,
        candidate_run_id=candidate_run.id,
        k=k,
        success_rate_delta=round(cand_metrics.task_success_rate - base_metrics.task_success_rate, 4),
        pass_k_delta=round(cand_pk - base_pk, 4),
        p95_latency_delta_ms=round(cand_metrics.p95_latency_ms - base_metrics.p95_latency_ms, 3),
        avg_cost_delta_usd=round(cand_metrics.avg_cost_per_trial_usd - base_metrics.avg_cost_per_trial_usd, 8),
        failure_distribution_delta=failure_delta,
        regressed_tasks=regressed,
        improved_tasks=improved,
        regression_detected=regression_detected,
        baseline=base_metrics,
        candidate=cand_metrics,
    )
