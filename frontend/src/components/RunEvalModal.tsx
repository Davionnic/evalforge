import { useState } from "react";
import { Play, X } from "lucide-react";
import { api } from "../api/client";
import type {
  DatasetSummary,
  EvalRunDetail,
  GraderCatalogItem,
  GraderConfig,
  PromptTemplate,
  ProviderCatalogItem,
} from "../types";

interface RunEvalModalProps {
  datasets: DatasetSummary[];
  prompts: PromptTemplate[];
  providers: ProviderCatalogItem[];
  gradersCatalog: GraderCatalogItem[];
  onClose: () => void;
  onCreated: (run: EvalRunDetail) => void;
}

export function RunEvalModal({
  datasets,
  prompts,
  providers,
  gradersCatalog,
  onClose,
  onCreated,
}: RunEvalModalProps) {
  const [datasetId, setDatasetId] = useState<number>(datasets[0]?.id ?? 0);
  const [promptId, setPromptId] = useState<number>(prompts[0]?.id ?? 0);
  const [provider, setProvider] = useState<string>(providers[0]?.id ?? "mock");
  const initialModels = providers[0]?.models ?? ["evalforge-frontier-v2"];
  const [model, setModel] = useState<string>(initialModels[0] ?? "evalforge-frontier-v2");
  const [temperature, setTemperature] = useState<number>(0);
  const [name, setName] = useState<string>("");
  const [useCustomGraders, setUseCustomGraders] = useState<boolean>(false);
  const [selectedGraders, setSelectedGraders] = useState<string[]>([
    "cosine_similarity",
    "pii_guardrail",
    "llm_judge",
  ]);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const activeProvider = providers.find((p) => p.id === provider);

  const handleProviderChange = (nextProvider: string) => {
    setProvider(nextProvider);
    const found = providers.find((p) => p.id === nextProvider);
    if (found && found.models.length > 0) {
      setModel(found.models[0]);
    }
  };

  const toggleGrader = (graderType: string) => {
    setSelectedGraders((prev) =>
      prev.includes(graderType)
        ? prev.filter((g) => g !== graderType)
        : [...prev, graderType]
    );
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!datasetId || !promptId) return;
    setSubmitting(true);
    setError(null);
    try {
      const ds = datasets.find((d) => d.id === datasetId);
      const pr = prompts.find((p) => p.id === promptId);
      const runName =
        name.trim() ||
        `${ds?.name ?? "Eval"} · ${model} (v${pr?.version ?? 1})`;

      const gradersPayload: GraderConfig[] | undefined = useCustomGraders
        ? selectedGraders.map((t) => {
            const meta = gradersCatalog.find((g) => g.type === t);
            return {
              type: t,
              name: meta?.label ?? t,
              threshold: meta?.default_threshold ?? 0.7,
              weight: 1.0,
            };
          })
        : undefined;

      const created = await api.createRun({
        name: runName,
        dataset_id: datasetId,
        prompt_id: promptId,
        provider,
        model,
        temperature,
        graders: gradersPayload,
      });
      onCreated(created);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to run evaluation.");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-card" onClick={(e) => e.stopPropagation()}>
        <div className="card-header">
          <h2 className="card-title" style={{ fontSize: 18 }}>
            Launch Evaluation Experiment
          </h2>
          <button
            id="btn-close-run-modal"
            type="button"
            className="btn btn-sm"
            onClick={onClose}
            aria-label="Close modal"
          >
            <X size={15} />
          </button>
        </div>

        {error && <div className="alert-error">{error}</div>}

        <form onSubmit={handleSubmit} style={{ display: "flex", flexDirection: "column", gap: 16 }}>
          <div className="field">
            <label htmlFor="run-name-input">Experiment Name (optional)</label>
            <input
              id="run-name-input"
              className="input"
              placeholder="e.g., RAG v2 Prompt + frontier-v2 candidate"
              value={name}
              onChange={(e) => setName(e.target.value)}
            />
          </div>

          <div className="form-grid">
            <div className="field">
              <label htmlFor="run-dataset-select">Benchmark Dataset</label>
              <select
                id="run-dataset-select"
                className="select"
                value={datasetId}
                onChange={(e) => setDatasetId(Number(e.target.value))}
              >
                {datasets.map((ds) => (
                  <option key={ds.id} value={ds.id}>
                    {ds.name} ({ds.case_count} cases · {ds.domain})
                  </option>
                ))}
              </select>
            </div>

            <div className="field">
              <label htmlFor="run-prompt-select">Prompt Template Version</label>
              <select
                id="run-prompt-select"
                className="select"
                value={promptId}
                onChange={(e) => setPromptId(Number(e.target.value))}
              >
                {prompts.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.slug} v{p.version} — {p.name}
                  </option>
                ))}
              </select>
            </div>

            <div className="field">
              <label htmlFor="run-provider-select">LLM Provider</label>
              <select
                id="run-provider-select"
                className="select"
                value={provider}
                onChange={(e) => handleProviderChange(e.target.value)}
              >
                {providers.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.name} {p.configured ? "" : "(API key required)"}
                  </option>
                ))}
              </select>
            </div>

            <div className="field">
              <label htmlFor="run-model-select">Model</label>
              <select
                id="run-model-select"
                className="select"
                value={model}
                onChange={(e) => setModel(e.target.value)}
              >
                {(activeProvider?.models ?? [model]).map((m) => (
                  <option key={m} value={m}>
                    {m}
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div className="field" style={{ maxWidth: 200 }}>
            <label htmlFor="run-temp-input">Temperature ({temperature.toFixed(1)})</label>
            <input
              id="run-temp-input"
              type="range"
              min="0"
              max="1"
              step="0.1"
              value={temperature}
              onChange={(e) => setTemperature(Number(e.target.value))}
            />
          </div>

          <div style={{ borderTop: "1px solid var(--border-subtle)", paddingTop: 12 }}>
            <label style={{ display: "flex", alignItems: "center", gap: 8, fontWeight: 600, fontSize: 13 }}>
              <input
                type="checkbox"
                checked={useCustomGraders}
                onChange={(e) => setUseCustomGraders(e.target.checked)}
              />
              Override domain-default graders
            </label>
            {useCustomGraders && (
              <div
                style={{
                  display: "grid",
                  gridTemplateColumns: "repeat(2, minmax(0, 1fr))",
                  gap: 8,
                  marginTop: 10,
                }}
              >
                {gradersCatalog.map((g) => (
                  <label
                    key={g.type}
                    style={{
                      display: "flex",
                      alignItems: "center",
                      gap: 7,
                      fontSize: 12.5,
                      padding: "6px 8px",
                      borderRadius: 6,
                      background: "var(--bg-subtle)",
                    }}
                  >
                    <input
                      type="checkbox"
                      checked={selectedGraders.includes(g.type)}
                      onChange={() => toggleGrader(g.type)}
                    />
                    <span>{g.label}</span>
                  </label>
                ))}
              </div>
            )}
          </div>

          <div style={{ display: "flex", justifyContent: "flex-end", gap: 10, marginTop: 4 }}>
            <button type="button" className="btn" onClick={onClose}>
              Cancel
            </button>
            <button
              id="btn-submit-eval-run"
              type="submit"
              className="btn btn-primary"
              disabled={submitting}
            >
              <Play size={14} />
              {submitting ? "Running Evaluation..." : "Run Benchmark"}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
