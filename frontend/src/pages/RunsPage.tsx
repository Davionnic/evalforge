import { useEffect, useState } from "react";
import { ArrowLeft, Play, Trash2 } from "lucide-react";
import { api } from "../api/client";
import { ScoreBar } from "../components/ScoreBar";
import { StatusBadge } from "../components/StatusBadge";
import type { EvalRunDetail, EvalRunSummary } from "../types";

interface RunsPageProps {
  runs: EvalRunSummary[];
  selectedRunId: number | null;
  onSelectRun: (runId: number | null) => void;
  onLaunchRun: () => void;
  onRefresh: () => void;
}

export function RunsPage({
  runs,
  selectedRunId,
  onSelectRun,
  onLaunchRun,
  onRefresh,
}: RunsPageProps) {
  const [detail, setDetail] = useState<EvalRunDetail | null>(null);
  const [loadingDetail, setLoadingDetail] = useState(false);

  useEffect(() => {
    if (selectedRunId == null) {
      setDetail(null);
      return;
    }
    let cancelled = false;
    setLoadingDetail(true);
    api
      .getRun(selectedRunId)
      .then((data) => {
        if (!cancelled) setDetail(data);
      })
      .finally(() => {
        if (!cancelled) setLoadingDetail(false);
      });
    return () => {
      cancelled = true;
    };
  }, [selectedRunId]);

  const handleDelete = async (id: number, e: React.MouseEvent) => {
    e.stopPropagation();
    await api.deleteRun(id);
    if (selectedRunId === id) onSelectRun(null);
    onRefresh();
  };

  if (selectedRunId !== null) {
    return (
      <div>
        <header className="page-header">
          <div>
            <button
              id="btn-back-to-runs"
              className="btn btn-sm"
              style={{ marginBottom: 10 }}
              onClick={() => onSelectRun(null)}
            >
              <ArrowLeft size={14} />
              All Experiments
            </button>
            <h1 className="page-title">
              {detail ? detail.name : `Loading Run #${selectedRunId}...`}
            </h1>
            {detail && (
              <p className="page-subtitle">
                Dataset <span className="mono">{detail.dataset_name}</span> · Prompt{" "}
                <span className="mono">
                  {detail.prompt_name} v{detail.prompt_version}
                </span>{" "}
                · Model{" "}
                <span className="mono">
                  {detail.provider}/{detail.model}
                </span>
              </p>
            )}
          </div>
        </header>

        {loadingDetail || !detail ? (
          <div className="card">Loading case traces...</div>
        ) : (
          <>
            <section className="kpi-grid">
              <div className="card">
                <div className="kpi-label">Pass Rate</div>
                <div className="kpi-value">{(detail.pass_rate * 100).toFixed(1)}%</div>
                <div className="kpi-meta">
                  {detail.passed_cases} of {detail.total_cases} cases passed
                </div>
              </div>
              <div className="card">
                <div className="kpi-label">Weighted Score</div>
                <div className="kpi-value mono">{detail.avg_score.toFixed(3)}</div>
                <div className="kpi-meta">{detail.grader_configs.length} active graders</div>
              </div>
              <div className="card">
                <div className="kpi-label">Latency p50 / p95</div>
                <div className="kpi-value mono" style={{ fontSize: 22 }}>
                  {detail.p50_latency_ms.toFixed(0)} / {detail.p95_latency_ms.toFixed(0)}ms
                </div>
                <div className="kpi-meta">Avg {detail.avg_latency_ms.toFixed(0)}ms</div>
              </div>
              <div className="card">
                <div className="kpi-label">Tokens & Spend</div>
                <div className="kpi-value mono" style={{ fontSize: 22 }}>
                  ${detail.total_cost_usd.toFixed(5)}
                </div>
                <div className="kpi-meta">
                  {detail.total_prompt_tokens} in / {detail.total_completion_tokens} out
                </div>
              </div>
            </section>

            <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
              {detail.results.map((res) => (
                <article key={res.id} className="card">
                  <div className="card-header">
                    <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
                      <StatusBadge
                        variant={res.passed ? "pass" : "fail"}
                        label={res.passed ? "PASS" : "FAIL"}
                      />
                      <h2 className="card-title">{res.test_case_name}</h2>
                    </div>
                    <div style={{ display: "flex", alignItems: "center", gap: 14, fontSize: 12 }}>
                      <span className="mono">Score {res.overall_score.toFixed(3)}</span>
                      <span className="mono">{res.latency_ms.toFixed(0)}ms</span>
                      <span className="mono">${res.cost_usd.toFixed(6)}</span>
                    </div>
                  </div>

                  <div className="split-2" style={{ marginBottom: 14 }}>
                    <div>
                      <div className="kpi-label" style={{ marginBottom: 6 }}>
                        Actual Model Output
                      </div>
                      <pre className="code-box">{res.actual_output || res.error || "(empty)"}</pre>
                    </div>
                    <div>
                      <div className="kpi-label" style={{ marginBottom: 6 }}>
                        Expected Reference
                      </div>
                      <pre className="code-box">{res.expected_output || "—"}</pre>
                    </div>
                  </div>

                  <div className="table-wrap">
                    <table>
                      <thead>
                        <tr>
                          <th>Grader</th>
                          <th>Status</th>
                          <th>Score</th>
                          <th>Rationale</th>
                        </tr>
                      </thead>
                      <tbody>
                        {res.grader_scores.map((gs) => (
                          <tr key={gs.name}>
                            <td style={{ fontWeight: 600 }}>{gs.name}</td>
                            <td>
                              <StatusBadge
                                variant={gs.passed ? "pass" : "fail"}
                                label={gs.passed ? "Pass" : "Fail"}
                              />
                            </td>
                            <td style={{ width: 160 }}>
                              <ScoreBar value={gs.score} showPercent={false} />
                            </td>
                            <td style={{ color: "var(--ink-secondary)" }}>{gs.reason}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </article>
              ))}
            </div>
          </>
        )}
      </div>
    );
  }

  return (
    <div>
      <header className="page-header">
        <div>
          <h1 className="page-title">Experiments & Traces</h1>
          <p className="page-subtitle">
            Execute benchmark suites across models and inspect case-level grading rationales.
          </p>
        </div>
        <button id="btn-runs-launch" className="btn btn-primary" onClick={onLaunchRun}>
          <Play size={14} />
          New Eval Run
        </button>
      </header>

      <section className="card">
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>ID</th>
                <th>Experiment</th>
                <th>Dataset</th>
                <th>Model</th>
                <th>Pass Rate</th>
                <th>Score</th>
                <th>p95 Latency</th>
                <th>Cost</th>
                <th></th>
              </tr>
            </thead>
            <tbody>
              {runs.map((run) => (
                <tr
                  key={run.id}
                  className="clickable"
                  onClick={() => onSelectRun(run.id)}
                >
                  <td className="mono">#{run.id}</td>
                  <td>
                    <div style={{ fontWeight: 600 }}>{run.name}</div>
                    <div style={{ fontSize: 12, color: "var(--ink-muted)" }}>
                      {run.prompt_name} v{run.prompt_version}
                    </div>
                  </td>
                  <td>
                    <StatusBadge variant="neutral" label={run.dataset_name} />
                  </td>
                  <td className="mono" style={{ fontSize: 12 }}>
                    {run.provider}/{run.model}
                  </td>
                  <td>
                    <ScoreBar value={run.pass_rate} />
                  </td>
                  <td className="mono">{run.avg_score.toFixed(3)}</td>
                  <td className="mono">{run.p95_latency_ms.toFixed(0)}ms</td>
                  <td className="mono">${run.total_cost_usd.toFixed(5)}</td>
                  <td>
                    <button
                      type="button"
                      className="btn btn-sm btn-danger"
                      onClick={(e) => handleDelete(run.id, e)}
                      aria-label={`Delete run ${run.id}`}
                    >
                      <Trash2 size={13} />
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
