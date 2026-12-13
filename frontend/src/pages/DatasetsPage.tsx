import { useEffect, useState } from "react";
import { Download, Plus, Upload } from "lucide-react";
import { api } from "../api/client";
import { StatusBadge } from "../components/StatusBadge";
import type { DatasetDetail, DatasetSummary } from "../types";

interface DatasetsPageProps {
  datasets: DatasetSummary[];
  onRefresh: () => void;
}

export function DatasetsPage({ datasets, onRefresh }: DatasetsPageProps) {
  const [selectedId, setSelectedId] = useState<number>(datasets[0]?.id ?? 0);
  const [detail, setDetail] = useState<DatasetDetail | null>(null);
  const [showNewDataset, setShowNewDataset] = useState(false);
  const [showImport, setShowImport] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // New dataset form state
  const [dsName, setDsName] = useState("");
  const [dsDomain, setDsDomain] = useState("rag");
  const [dsDescription, setDsDescription] = useState("");

  // JSONL bulk import state
  const [jsonlText, setJsonlText] = useState(
    '{"name": "New Policy Case", "input_vars": {"question": "What is the API timeout?"}, "context": "All API requests time out after 30 seconds.", "expected_output": "All API requests time out after 30 seconds."}'
  );

  useEffect(() => {
    if (!selectedId && datasets.length > 0) {
      setSelectedId(datasets[0].id);
    }
  }, [datasets, selectedId]);

  const loadDetail = (id: number) => {
    if (!id) return;
    api.getDataset(id).then(setDetail).catch((err) => setError(String(err)));
  };

  useEffect(() => {
    loadDetail(selectedId);
  }, [selectedId]);

  const handleCreateDataset = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    try {
      const created = await api.createDataset({
        name: dsName.trim(),
        description: dsDescription.trim(),
        domain: dsDomain,
        tags: [dsDomain],
      });
      setDsName("");
      setDsDescription("");
      setShowNewDataset(false);
      onRefresh();
      setSelectedId(created.id);
      setDetail(created);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to create dataset.");
    }
  };

  const handleImportJsonl = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedId) return;
    setError(null);
    try {
      await api.importJsonl(selectedId, jsonlText);
      setShowImport(false);
      onRefresh();
      loadDetail(selectedId);
    } catch (err) {
      setError(err instanceof Error ? err.message : "JSONL import failed.");
    }
  };

  return (
    <div>
      <header className="page-header">
        <div>
          <h1 className="page-title">Benchmark Datasets</h1>
          <p className="page-subtitle">
            Curate golden test suites with RAG source contexts, expected answers, and JSON Schemas.
          </p>
        </div>
        <div style={{ display: "flex", gap: 10 }}>
          {selectedId > 0 && (
            <>
              <a
                className="btn"
                href={`/api/datasets/${selectedId}/export-jsonl`}
                download={`${detail?.name ?? "dataset"}.jsonl`}
              >
                <Download size={14} />
                Export JSONL
              </a>
              <button
                id="btn-open-jsonl-import"
                className="btn"
                onClick={() => setShowImport((v) => !v)}
              >
                <Upload size={14} />
                Import JSONL
              </button>
            </>
          )}
          <button
            id="btn-new-dataset"
            className="btn btn-primary"
            onClick={() => setShowNewDataset((v) => !v)}
          >
            <Plus size={14} />
            New Dataset
          </button>
        </div>
      </header>

      {error && <div className="alert-error">{error}</div>}

      {showNewDataset && (
        <section className="card" style={{ marginBottom: 18 }}>
          <h2 className="card-title" style={{ marginBottom: 12 }}>
            Create Evaluation Dataset
          </h2>
          <form onSubmit={handleCreateDataset} style={{ display: "flex", flexDirection: "column", gap: 12 }}>
            <div className="form-grid">
              <div className="field">
                <label htmlFor="new-ds-name">Dataset Name</label>
                <input
                  id="new-ds-name"
                  className="input"
                  required
                  placeholder="e.g., customer-rag-v2"
                  value={dsName}
                  onChange={(e) => setDsName(e.target.value)}
                />
              </div>
              <div className="field">
                <label htmlFor="new-ds-domain">Domain Preset</label>
                <select
                  id="new-ds-domain"
                  className="select"
                  value={dsDomain}
                  onChange={(e) => setDsDomain(e.target.value)}
                >
                  <option value="rag">RAG Grounded QA</option>
                  <option value="extraction">Structured JSON Extraction</option>
                  <option value="classification">Classification / Routing</option>
                  <option value="general">General QA</option>
                </select>
              </div>
            </div>
            <div className="field">
              <label htmlFor="new-ds-desc">Description</label>
              <input
                id="new-ds-desc"
                className="input"
                placeholder="What capabilities or edge cases does this suite benchmark?"
                value={dsDescription}
                onChange={(e) => setDsDescription(e.target.value)}
              />
            </div>
            <div style={{ display: "flex", justifyContent: "flex-end", gap: 8 }}>
              <button type="button" className="btn" onClick={() => setShowNewDataset(false)}>
                Cancel
              </button>
              <button type="submit" className="btn btn-primary">
                Create Dataset
              </button>
            </div>
          </form>
        </section>
      )}

      {showImport && selectedId > 0 && (
        <section className="card" style={{ marginBottom: 18 }}>
          <h2 className="card-title" style={{ marginBottom: 8 }}>
            Bulk Import JSONL into {detail?.name}
          </h2>
          <form onSubmit={handleImportJsonl} style={{ display: "flex", flexDirection: "column", gap: 12 }}>
            <textarea
              id="jsonl-import-textarea"
              className="textarea mono"
              value={jsonlText}
              onChange={(e) => setJsonlText(e.target.value)}
            />
            <div style={{ display: "flex", justifyContent: "flex-end", gap: 8 }}>
              <button type="button" className="btn" onClick={() => setShowImport(false)}>
                Cancel
              </button>
              <button id="btn-submit-jsonl" type="submit" className="btn btn-primary">
                Import Cases
              </button>
            </div>
          </form>
        </section>
      )}

      <div style={{ display: "grid", gridTemplateColumns: "280px 1fr", gap: 18, alignItems: "start" }}>
        <aside className="card" style={{ padding: 12 }}>
          <div className="kpi-label" style={{ padding: "4px 8px 10px" }}>
            Suites ({datasets.length})
          </div>
          <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
            {datasets.map((ds) => {
              const active = ds.id === selectedId;
              return (
                <button
                  key={ds.id}
                  type="button"
                  onClick={() => setSelectedId(ds.id)}
                  style={{
                    textAlign: "left",
                    padding: "10px 12px",
                    borderRadius: 8,
                    border: active ? "1px solid var(--accent)" : "1px solid transparent",
                    background: active ? "var(--accent-soft)" : "transparent",
                    cursor: "pointer",
                  }}
                >
                  <div style={{ fontWeight: 700, color: "var(--ink-primary)" }}>{ds.name}</div>
                  <div style={{ fontSize: 12, color: "var(--ink-muted)", marginTop: 2 }}>
                    {ds.case_count} cases · {ds.domain}
                  </div>
                </button>
              );
            })}
          </div>
        </aside>

        <section className="card">
          {!detail ? (
            <div>Select a dataset to view test cases.</div>
          ) : (
            <>
              <div className="card-header">
                <div>
                  <h2 className="card-title" style={{ fontSize: 17 }}>
                    {detail.name}
                  </h2>
                  <p style={{ margin: "4px 0 0", fontSize: 13, color: "var(--ink-secondary)" }}>
                    {detail.description}
                  </p>
                </div>
                <StatusBadge variant="accent" label={detail.domain} />
              </div>

              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Case Name</th>
                      <th>Input Variables</th>
                      <th>Expected Output / Schema</th>
                    </tr>
                  </thead>
                  <tbody>
                    {detail.cases.map((tc) => (
                      <tr key={tc.id}>
                        <td style={{ fontWeight: 600, minWidth: 180 }}>{tc.name}</td>
                        <td>
                          <pre className="code-box" style={{ maxWidth: 360 }}>
                            {JSON.stringify(tc.input_vars, null, 2)}
                          </pre>
                        </td>
                        <td>
                          <pre className="code-box" style={{ maxWidth: 380 }}>
                            {tc.expected_output || "Schema-validated"}
                          </pre>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </>
          )}
        </section>
      </div>
    </div>
  );
}
