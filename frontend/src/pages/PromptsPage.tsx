import { useState } from "react";
import { Eye, Plus } from "lucide-react";
import { api } from "../api/client";
import { StatusBadge } from "../components/StatusBadge";
import type { PromptTemplate } from "../types";

interface PromptsPageProps {
  prompts: PromptTemplate[];
  onRefresh: () => void;
}

export function PromptsPage({ prompts, onRefresh }: PromptsPageProps) {
  const [slug, setSlug] = useState("rag-policy-assistant");
  const [name, setName] = useState("RAG Policy Assistant (Refined)");
  const [description, setDescription] = useState("Tighter citation and refusal instructions.");
  const [systemPrompt, setSystemPrompt] = useState(
    "You are a precise enterprise policy assistant. Answer ONLY using the provided context."
  );
  const [userTemplate, setUserTemplate] = useState(
    "Context:\n{{ context }}\n\nQuestion: {{ question }}\n\nAnswer:"
  );
  const [previewVars, setPreviewVars] = useState(
    '{\n  "context": "Annual plans qualify for refunds within 14 days.",\n  "question": "What is the refund window?"\n}'
  );
  const [previewOutput, setPreviewOutput] = useState<{
    rendered_system: string;
    rendered_user: string;
    missing_variables: string[];
  } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);

  const loadIntoEditor = (p: PromptTemplate) => {
    setSlug(p.slug);
    setName(p.name);
    setDescription(p.description);
    setSystemPrompt(p.system_prompt);
    setUserTemplate(p.user_template);
  };

  const handlePreview = async () => {
    setError(null);
    try {
      const parsedVars = JSON.parse(previewVars);
      const res = await api.previewPrompt({
        system_prompt: systemPrompt,
        user_template: userTemplate,
        variables: parsedVars,
      });
      setPreviewOutput(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Invalid JSON variables.");
    }
  };

  const handlePublish = async (e: React.FormEvent) => {
    e.preventDefault();
    setSaving(true);
    setError(null);
    try {
      await api.createPrompt({
        slug: slug.trim(),
        name: name.trim(),
        description: description.trim(),
        system_prompt: systemPrompt,
        user_template: userTemplate,
        tags: ["custom"],
      });
      onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to publish prompt version.");
    } finally {
      setSaving(false);
    }
  };

  return (
    <div>
      <header className="page-header">
        <div>
          <h1 className="page-title">Prompt Registry & Playground</h1>
          <p className="page-subtitle">
            Version system and user templates with automatic variable extraction and live rendering preview.
          </p>
        </div>
      </header>

      {error && <div className="alert-error">{error}</div>}

      <div className="split-2" style={{ alignItems: "start", marginBottom: 22 }}>
        <section className="card">
          <div className="card-header">
            <h2 className="card-title">Publish New Prompt Version</h2>
          </div>
          <form onSubmit={handlePublish} style={{ display: "flex", flexDirection: "column", gap: 12 }}>
            <div className="form-grid">
              <div className="field">
                <label htmlFor="prompt-slug">Template Slug (auto-increments version)</label>
                <input
                  id="prompt-slug"
                  className="input mono"
                  required
                  value={slug}
                  onChange={(e) => setSlug(e.target.value)}
                />
              </div>
              <div className="field">
                <label htmlFor="prompt-name">Display Name</label>
                <input
                  id="prompt-name"
                  className="input"
                  required
                  value={name}
                  onChange={(e) => setName(e.target.value)}
                />
              </div>
            </div>
            <div className="field">
              <label htmlFor="prompt-desc">Changelog Note</label>
              <input
                id="prompt-desc"
                className="input"
                value={description}
                onChange={(e) => setDescription(e.target.value)}
              />
            </div>
            <div className="field">
              <label htmlFor="prompt-system">System Prompt</label>
              <textarea
                id="prompt-system"
                className="textarea mono"
                value={systemPrompt}
                onChange={(e) => setSystemPrompt(e.target.value)}
              />
            </div>
            <div className="field">
              <label htmlFor="prompt-user">User Template (use {"{{ variable }}"} placeholders)</label>
              <textarea
                id="prompt-user"
                className="textarea mono"
                required
                value={userTemplate}
                onChange={(e) => setUserTemplate(e.target.value)}
              />
            </div>
            <div style={{ display: "flex", justifyContent: "space-between", gap: 10 }}>
              <button
                id="btn-preview-prompt"
                type="button"
                className="btn"
                onClick={handlePreview}
              >
                <Eye size={14} />
                Render Preview
              </button>
              <button
                id="btn-publish-prompt"
                type="submit"
                className="btn btn-primary"
                disabled={saving}
              >
                <Plus size={14} />
                {saving ? "Publishing..." : "Publish Version"}
              </button>
            </div>
          </form>
        </section>

        <section className="card">
          <div className="card-header">
            <h2 className="card-title">Live Variable Preview</h2>
          </div>
          <div className="field" style={{ marginBottom: 14 }}>
            <label htmlFor="preview-vars-json">Sample Input Variables (JSON)</label>
            <textarea
              id="preview-vars-json"
              className="textarea mono"
              value={previewVars}
              onChange={(e) => setPreviewVars(e.target.value)}
            />
          </div>
          {previewOutput ? (
            <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
              {previewOutput.missing_variables.length > 0 && (
                <StatusBadge
                  variant="warn"
                  label={`Missing: ${previewOutput.missing_variables.join(", ")}`}
                />
              )}
              <div>
                <div className="kpi-label" style={{ marginBottom: 5 }}>
                  Rendered User Prompt
                </div>
                <pre className="code-box">{previewOutput.rendered_user}</pre>
              </div>
            </div>
          ) : (
            <div style={{ color: "var(--ink-muted)", fontSize: 13 }}>
              Click <strong>Render Preview</strong> to validate variable interpolation before running an evaluation.
            </div>
          )}
        </section>
      </div>

      <section className="card">
        <div className="card-header">
          <h2 className="card-title">Registered Prompt Versions ({prompts.length})</h2>
        </div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Slug & Version</th>
                <th>Name</th>
                <th>Variables</th>
                <th>Description</th>
                <th></th>
              </tr>
            </thead>
            <tbody>
              {prompts.map((p) => (
                <tr key={p.id}>
                  <td>
                    <span className="mono" style={{ fontWeight: 600 }}>
                      {p.slug}
                    </span>{" "}
                    <StatusBadge variant="accent" label={`v${p.version}`} />
                  </td>
                  <td style={{ fontWeight: 600 }}>{p.name}</td>
                  <td>
                    <div style={{ display: "flex", gap: 5, flexWrap: "wrap" }}>
                      {p.variables.map((v) => (
                        <StatusBadge key={v} variant="neutral" label={`{{ ${v} }}`} />
                      ))}
                    </div>
                  </td>
                  <td style={{ color: "var(--ink-secondary)" }}>{p.description}</td>
                  <td>
                    <button
                      type="button"
                      className="btn btn-sm"
                      onClick={() => loadIntoEditor(p)}
                    >
                      Clone to Editor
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
