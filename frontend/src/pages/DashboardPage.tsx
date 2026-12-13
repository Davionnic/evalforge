import { ArrowRight, Play } from "lucide-react";
import { ScoreBar } from "../components/ScoreBar";
import { StatusBadge } from "../components/StatusBadge";
import type { DashboardOverview } from "../types";

interface DashboardPageProps {
  overview: DashboardOverview | null;
  onLaunchRun: () => void;
  onInspectRun: (runId: number) => void;
  onOpenCompare: () => void;
}

export function DashboardPage({
  overview,
  onLaunchRun,
  onInspectRun,
  onOpenCompare,
}: DashboardPageProps) {
  if (!overview) {
    return <div className="card">Loading evaluation telemetry...</div>;
  }

  return (
    <div>
      <header className="page-header">
        <div>
          <h1 className="page-title">Evaluation Overview</h1>
          <p className="page-subtitle">
            Monitor pass rates, tail latency, token spend, and regression health across LLM releases.
          </p>
        </div>
        <div style={{ display: "flex", gap: 10 }}>
          <button id="btn-overview-compare" className="btn" onClick={onOpenCompare}>
            Compare Runs
            <ArrowRight size={14} />
          </button>
          <button id="btn-overview-launch" className="btn btn-primary" onClick={onLaunchRun}>
            <Play size={14} />
            New Eval Run
          </button>
        </div>
      </header>

      <section className="kpi-grid" aria-label="Key metrics">
        <div className="card">
          <div className="kpi-label">Avg Pass Rate</div>
          <div className="kpi-value">{(overview.avg_pass_rate * 100).toFixed(1)}%</div>
          <div className="kpi-meta">Across {overview.total_runs} completed runs</div>
        </div>
        <div className="card">
          <div className="kpi-label">Benchmark Coverage</div>
          <div className="kpi-value">{overview.total_test_cases}</div>
          <div className="kpi-meta">
            {overview.total_datasets} datasets · {overview.total_prompts} prompt versions
          </div>
        </div>
        <div className="card">
          <div className="kpi-label">Mean p95 Latency</div>
          <div className="kpi-value mono">{overview.avg_p95_latency_ms.toFixed(0)}ms</div>
          <div className="kpi-meta">End-to-end provider completion</div>
        </div>
        <div className="card">
          <div className="kpi-label">Cumulative Spend</div>
          <div className="kpi-value mono">${overview.total_cost_usd.toFixed(4)}</div>
          <div className="kpi-meta">Token-weighted across models</div>
        </div>
      </section>

      <section className="card" style={{ marginBottom: 22 }}>
        <div className="card-header">
          <div>
            <h2 className="card-title">Pass Rate Across Experiments</h2>
            <div style={{ fontSize: 12.5, color: "var(--ink-muted)" }}>
              Click any bar to inspect case-level traces and grader rationales
            </div>
          </div>
        </div>
        <div className="chart-bars">
          {overview.pass_rate_trend.map((pt) => {
            const barColor =
              pt.pass_rate >= 85
                ? "var(--pass)"
                : pt.pass_rate >= 60
                  ? "var(--warn)"
                  : "var(--fail)";
            return (
              <div
                key={pt.run_id}
                className="chart-col"
                style={{ cursor: "pointer" }}
                onClick={() => onInspectRun(pt.run_id)}
                title={`${pt.name} — ${pt.pass_rate}% pass rate (${pt.p95_latency_ms}ms p95)`}
              >
                <span className="chart-bar-val">{pt.pass_rate.toFixed(0)}%</span>
                <div className="chart-bar-shell">
                  <div
                    className="chart-bar-fill"
                    style={{ height: `${Math.max(6, pt.pass_rate)}%`, background: barColor }}
                  />
                </div>
                <span className="chart-bar-label">#{pt.run_id} {pt.model.replace("evalforge-", "")}</span>
              </div>
            );
          })}
        </div>
      </section>

      <section className="card">
        <div className="card-header">
          <h2 className="card-title">Recent Evaluation Runs</h2>
        </div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Run</th>
                <th>Dataset</th>
                <th>Model</th>
                <th>Pass Rate</th>
                <th>Avg Score</th>
                <th>p95 Latency</th>
                <th>Cost</th>
              </tr>
            </thead>
            <tbody>
              {overview.recent_runs.map((run) => (
                <tr
                  key={run.id}
                  className="clickable"
                  onClick={() => onInspectRun(run.id)}
                >
                  <td>
                    <div style={{ fontWeight: 600 }}>{run.name}</div>
                    <div style={{ fontSize: 12, color: "var(--ink-muted)" }}>
                      #{run.id} · {run.prompt_name} v{run.prompt_version}
                    </div>
                  </td>
                  <td>
                    <StatusBadge variant="neutral" label={run.dataset_name} />
                  </td>
                  <td>
                    <span className="mono" style={{ fontSize: 12 }}>
                      {run.provider}/{run.model}
                    </span>
                  </td>
                  <td>
                    <ScoreBar value={run.pass_rate} />
                  </td>
                  <td className="mono">{run.avg_score.toFixed(3)}</td>
                  <td className="mono">{run.p95_latency_ms.toFixed(0)}ms</td>
                  <td className="mono">${run.total_cost_usd.toFixed(5)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
