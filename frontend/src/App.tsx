import { useCallback, useEffect, useState } from "react";
import {
  Activity,
  Database,
  FileCode2,
  FlaskConical,
  GitCompareArrows,
} from "lucide-react";
import { api } from "./api/client";
import { RunEvalModal } from "./components/RunEvalModal";
import { ComparePage } from "./pages/ComparePage";
import { DashboardPage } from "./pages/DashboardPage";
import { DatasetsPage } from "./pages/DatasetsPage";
import { PromptsPage } from "./pages/PromptsPage";
import { RunsPage } from "./pages/RunsPage";
import type {
  DashboardOverview,
  DatasetSummary,
  EvalRunDetail,
  EvalRunSummary,
  GraderCatalogItem,
  PromptTemplate,
  ProviderCatalogItem,
} from "./types";

type NavTab = "overview" | "runs" | "compare" | "datasets" | "prompts";

export function App() {
  const [tab, setTab] = useState<NavTab>("overview");
  const [selectedRunId, setSelectedRunId] = useState<number | null>(null);
  const [showRunModal, setShowRunModal] = useState(false);

  const [overview, setOverview] = useState<DashboardOverview | null>(null);
  const [datasets, setDatasets] = useState<DatasetSummary[]>([]);
  const [prompts, setPrompts] = useState<PromptTemplate[]>([]);
  const [runs, setRuns] = useState<EvalRunSummary[]>([]);
  const [providers, setProviders] = useState<ProviderCatalogItem[]>([]);
  const [graders, setGraders] = useState<GraderCatalogItem[]>([]);
  const [apiError, setApiError] = useState<string | null>(null);

  const refreshAll = useCallback(async () => {
    try {
      setApiError(null);
      const [ov, ds, pr, rn, prov, gr] = await Promise.all([
        api.getOverview(),
        api.listDatasets(),
        api.listPrompts(),
        api.listRuns(),
        api.getProviders(),
        api.getGraders(),
      ]);
      setOverview(ov);
      setDatasets(ds);
      setPrompts(pr);
      setRuns(rn);
      setProviders(prov);
      setGraders(gr);
    } catch (err) {
      setApiError(
        err instanceof Error
          ? err.message
          : "Unable to reach EvalForge API on /api."
      );
    }
  }, []);

  useEffect(() => {
    void refreshAll();
  }, [refreshAll]);

  const handleInspectRun = (runId: number) => {
    setSelectedRunId(runId);
    setTab("runs");
  };

  const handleRunCreated = (created: EvalRunDetail) => {
    setShowRunModal(false);
    void refreshAll();
    setSelectedRunId(created.id);
    setTab("runs");
  };

  const navItems: Array<{ id: NavTab; label: string; icon: typeof Activity }> = [
    { id: "overview", label: "Overview", icon: Activity },
    { id: "runs", label: "Experiments", icon: FlaskConical },
    { id: "compare", label: "Regression Diff", icon: GitCompareArrows },
    { id: "datasets", label: "Datasets", icon: Database },
    { id: "prompts", label: "Prompt Registry", icon: FileCode2 },
  ];

  return (
    <div className="app-shell">
      <aside className="sidebar" aria-label="Primary navigation">
        <div className="brand">
          <div className="brand-mark">EF</div>
          <div>
            <div className="brand-name">EvalForge</div>
            <div className="brand-sub">LLM Eval Workbench</div>
          </div>
        </div>

        <nav className="nav-list">
          {navItems.map((item) => {
            const Icon = item.icon;
            const active = tab === item.id;
            return (
              <button
                key={item.id}
                id={`nav-${item.id}`}
                type="button"
                className={`nav-item ${active ? "active" : ""}`}
                onClick={() => {
                  setTab(item.id);
                  if (item.id !== "runs") setSelectedRunId(null);
                }}
              >
                <Icon size={16} />
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>

        <div className="sidebar-footer">
          <strong>Multi-Provider Ready</strong>
          Local simulator active out of the box. Configure OpenAI, Anthropic, Gemini, or Ollama keys in{" "}
          <code>.env</code>.
        </div>
      </aside>

      <main className="main-content">
        {apiError && (
          <div className="alert-error">
            <strong>Backend connection error:</strong> {apiError}
          </div>
        )}

        {tab === "overview" && (
          <DashboardPage
            overview={overview}
            onLaunchRun={() => setShowRunModal(true)}
            onInspectRun={handleInspectRun}
            onOpenCompare={() => setTab("compare")}
          />
        )}

        {tab === "runs" && (
          <RunsPage
            runs={runs}
            selectedRunId={selectedRunId}
            onSelectRun={setSelectedRunId}
            onLaunchRun={() => setShowRunModal(true)}
            onRefresh={() => void refreshAll()}
          />
        )}

        {tab === "compare" && <ComparePage runs={runs} />}

        {tab === "datasets" && (
          <DatasetsPage datasets={datasets} onRefresh={() => void refreshAll()} />
        )}

        {tab === "prompts" && (
          <PromptsPage prompts={prompts} onRefresh={() => void refreshAll()} />
        )}
      </main>

      {showRunModal && (
        <RunEvalModal
          datasets={datasets}
          prompts={prompts}
          providers={providers}
          gradersCatalog={graders}
          onClose={() => setShowRunModal(false)}
          onCreated={handleRunCreated}
        />
      )}
    </div>
  );
}
export default App;
