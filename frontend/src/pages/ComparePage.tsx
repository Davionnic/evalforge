import { useEffect, useMemo, useState } from "react";
import { GitCompareArrows } from "lucide-react";
import { api } from "../api/client";
import { StatusBadge } from "../components/StatusBadge";
import type { EvalRunSummary, RunComparison } from "../types";

interface ComparePageProps {
  runs: EvalRunSummary[];
}

export function ComparePage({ runs }: ComparePageProps) {
  const datasetsWithMultiple = useMemo(() => {
    const counts = new Map<number, EvalRunSummary[]>();
    for (const r of runs) {
      const list = counts.get(r.dataset_id) ?? [];
      list.push(r);
      counts.set(r.dataset_id, list);
    }
    return Array.from(counts.values()).filter((list) => list.length >= 2);
  }, [runs]);

  const defaultPair = datasetsWithMultiple[0] ?? [];
  const [baselineId, setBaselineId] = useState<number>(
    defaultPair[defaultPair.length - 1]?.id ?? 0
  );
  const [candidateId, setCandidateId] = useState<number>(defaultPair[0]?.id ?? 0);
  const [comparison, setComparison] = useState<RunComparison | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    if (!baselineId && defaultPair.length >= 2) {
      setBaselineId(defaultPair[defaultPair.length - 1].id);
      setCandidateId(defaultPair[0].id);
    }
  }, [defaultPair, baselineId]);

  const baselineRun = runs.find((r) => r.id === baselineId);
  const compatibleCandidates = useMemo(() => {
    if (!baselineRun) return runs;
    return runs.filter((r) => r.dataset_id === baselineRun.dataset_id);
  }, [runs, baselineRun]);

  useEffect(() => {
    if (!baselineId || !candidateId) return;
    if (baselineRun && !compatibleCandidates.some((c) => c.id === candidateId)) {
      const first = compatibleCandidates.find((c) => c.id !== baselineId) ?? compatibleCandidates[0];
      if (first) setCandidateId(first.id);
      return;
    }

    let cancelled = false;
    setLoading(true);
    setError(null);
    api
      .compareRuns(baselineId, candidateId)
      .then((data) => {
        if (!cancelled) setComparison(data);
      })
      .catch((err) => {
        if (!cancelled) setError(err instanceof Error ? err.message : "Comparison failed.");
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [baselineId, candidateId, baselineRun, compatibleCandidates]);

  const formatDelta = (val: number, suffix = "", invert = false) => {
    const sign = val > 0 ? "+" : "";
    const positiveGood = invert ? val <= 0 : val >= 0;
    const color =
      Math.abs(val) < 0.0001
        ? "var(--ink-secondary)"
        : positiveGood
          ? "var(--pass)"
          : "var(--fail)";
    return (
      <span className="mono" style={{ color, fontWeight: 700 }}>
        {sign}
        {val.toFixed(suffix === "%" ? 1 : suffix === "ms" ? 0 : 4)}
        {suffix}
      </span>
    );
  };

  const coverageBlocked = comparison && (
    !comparison.baseline_complete || !comparison.candidate_complete ||
    comparison.missing_candidate_case_ids.length > 0
  );

  return (
    <div>
      <header className="page-header">
        <div>
          <h1 className="page-title">Side-by-Side Regression Diff</h1>
          <p className="page-subtitle">
            Compare any baseline experiment against a candidate model or prompt release on the same dataset.
          </p>
        </div>
      </header>

      <section className="card" style={{ marginBottom: 20 }}>
        <div className="form-grid">
          <div className="field">
            <label htmlFor="compare-baseline-select">Baseline Run</label>
            <select
              id="compare-baseline-select"
              className="select"
              value={baselineId}
              onChange={(e) => setBaselineId(Number(e.target.value))}
            >
              {runs.map((r) => (
                <option key={r.id} value={r.id}>
                  #{r.id} · {r.name} ({r.dataset_name}) — {(r.pass_rate * 100).toFixed(0)}%
                </option>
              ))}
            </select>
          </div>
          <div className="field">
            <label htmlFor="compare-candidate-select">Candidate Run (same dataset)</label>
            <select
              id="compare-candidate-select"
              className="select"
              value={candidateId}
              onChange={(e) => setCandidateId(Number(e.target.value))}
            >
              {compatibleCandidates.map((r) => (
                <option key={r.id} value={r.id}>
                  #{r.id} · {r.name} ({r.model}) — {(r.pass_rate * 100).toFixed(0)}%
                </option>
              ))}
            </select>
          </div>
        </div>
      </section>

      {error && <div className="alert-error">{error}</div>}
      {loading && <div className="card">Computing regression diff...</div>}

      {comparison && !loading && (
        <>
          <section className="kpi-grid">
            <div className="card">
              <div className="kpi-label">Pass Rate Delta</div>
              <div className="kpi-value">
                {formatDelta(comparison.pass_rate_delta * 100, "%")}
              </div>
              <div className="kpi-meta">
                {(comparison.baseline.pass_rate * 100).toFixed(1)}% →{" "}
                {(comparison.candidate.pass_rate * 100).toFixed(1)}%
              </div>
            </div>
            <div className="card">
              <div className="kpi-label">Regression Gate</div>
              <div className="kpi-value" style={{ fontSize: 22 }}>
                <StatusBadge
                  variant={comparison.has_regression ? "fail" : "pass"}
                  label={
                    coverageBlocked
                      ? "Incomplete Coverage"
                      : comparison.has_regression
                        ? comparison.regressions_count > 0
                          ? comparison.regressions_count + " Regression(s)"
                          : "Pass Rate Declined"
                        : "Safe to Ship"
                  }
                />
              </div>
              <div className="kpi-meta">
                {comparison.improvements_count} improved · {comparison.unchanged_pass_count} steady pass
              </div>
            </div>
            <div className="card">
              <div className="kpi-label">p95 Latency Delta</div>
              <div className="kpi-value">
                {formatDelta(comparison.p95_latency_delta_ms, "ms", true)}
              </div>
              <div className="kpi-meta">
                {comparison.baseline.p95_latency_ms.toFixed(0)}ms →{" "}
                {comparison.candidate.p95_latency_ms.toFixed(0)}ms
              </div>
            </div>
            <div className="card">
              <div className="kpi-label">Cost Delta</div>
              <div className="kpi-value" style={{ fontSize: 22 }}>
                {formatDelta(comparison.cost_delta_usd, "", true)}
              </div>
              <div className="kpi-meta">USD per full suite execution</div>
            </div>
          </section>

          <section className="card" style={{ marginBottom: 14 }}>
            <h2 className="card-title">Case Coverage</h2>
            <p>{comparison.case_diffs.length} shared cases</p>
            <p>
              Missing from candidate: {comparison.missing_candidate_case_ids.length}
              {comparison.missing_candidate_case_ids.length > 0 &&
                " (IDs: " + comparison.missing_candidate_case_ids.join(", ") + ")"}
            </p>
            <p>
              Added in candidate: {comparison.added_candidate_case_ids.length}
              {comparison.added_candidate_case_ids.length > 0 &&
                " (IDs: " + comparison.added_candidate_case_ids.join(", ") + ")"}
            </p>
            {(!comparison.baseline_complete || !comparison.candidate_complete) &&
              <p className="alert-error">One or both runs have incomplete result coverage.</p>}
            {coverageBlocked &&
              <p>Re-run both experiments on the same case set before using the regression gate.</p>}
          </section>
          <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
            {comparison.case_diffs.map((diff) => {
              const badgeMap = {
                regression: { variant: "fail" as const, label: "REGRESSION" },
                improvement: { variant: "pass" as const, label: "IMPROVED" },
                unchanged_fail: { variant: "warn" as const, label: "STILL FAILING" },
                unchanged_pass: { variant: "neutral" as const, label: "UNCHANGED PASS" },
              }[diff.status];

              return (
                <article key={diff.test_case_id} className="card">
                  <div className="card-header">
                    <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
                      <StatusBadge variant={badgeMap.variant} label={badgeMap.label} />
                      <h2 className="card-title">{diff.test_case_name}</h2>
                    </div>
                    <div style={{ display: "flex", alignItems: "center", gap: 12, fontSize: 12.5 }}>
                      <GitCompareArrows size={14} color="var(--ink-muted)" />
                      <span className="mono">
                        {diff.baseline_score.toFixed(2)} → {diff.candidate_score.toFixed(2)} (
                        {diff.score_delta >= 0 ? "+" : ""}
                        {diff.score_delta.toFixed(2)})
                      </span>
                    </div>
                  </div>
                  <div className="split-2">
                    <div>
                      <div className="kpi-label" style={{ marginBottom: 6 }}>
                        Baseline ({comparison.baseline.model}) ·{" "}
                        {diff.baseline_passed ? "PASS" : "FAIL"}
                      </div>
                      <pre className="code-box">{diff.baseline_output || "(empty)"}</pre>
                    </div>
                    <div>
                      <div className="kpi-label" style={{ marginBottom: 6 }}>
                        Candidate ({comparison.candidate.model}) ·{" "}
                        {diff.candidate_passed ? "PASS" : "FAIL"}
                      </div>
                      <pre className="code-box">{diff.candidate_output || "(empty)"}</pre>
                    </div>
                  </div>
                </article>
              );
            })}
          </div>
        </>
      )}
    </div>
  );
}
