import type {
  DashboardOverview,
  DatasetDetail,
  DatasetSummary,
  EvalRunDetail,
  EvalRunSummary,
  GraderCatalogItem,
  GraderConfig,
  PromptTemplate,
  ProviderCatalogItem,
  RunComparison,
  TestCase,
} from "../types";

const API_BASE = "/api";

function extractErrorDetail(detail: unknown): string {
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    const parts = detail
      .map((item) => {
        if (typeof item === "string") return item;
        if (item && typeof item === "object") {
          const entry = item as { loc?: unknown; msg?: unknown };
          const loc = Array.isArray(entry.loc)
            ? entry.loc.filter((p) => p !== "body").join(".")
            : "";
          const msg = typeof entry.msg === "string" ? entry.msg : JSON.stringify(item);
          return loc ? `${loc}: ${msg}` : msg;
        }
        return String(item);
      })
      .filter(Boolean);
    if (parts.length > 0) return parts.join("; ");
  }
  return JSON.stringify(detail);
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
    ...init,
  });
  if (!res.ok) {
    const body = await res.text();
    let message = `Request failed (${res.status})`;
    try {
      const parsed = JSON.parse(body);
      if (parsed.detail != null) message = extractErrorDetail(parsed.detail);
    } catch {
      if (body) message = body;
    }
    throw new Error(message);
  }
  if (res.status === 204) return undefined as T;
  return (await res.json()) as T;
}

export const api = {
  getOverview: () => request<DashboardOverview>("/meta/overview"),
  getProviders: () => request<ProviderCatalogItem[]>("/meta/providers"),
  getGraders: () => request<GraderCatalogItem[]>("/meta/graders"),

  listDatasets: () => request<DatasetSummary[]>("/datasets"),
  getDataset: (id: number) => request<DatasetDetail>(`/datasets/${id}`),
  createDataset: (payload: {
    name: string;
    description: string;
    domain: string;
    tags: string[];
  }) =>
    request<DatasetDetail>("/datasets", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  addTestCase: (
    datasetId: number,
    payload: {
      name: string;
      input_vars: Record<string, unknown>;
      expected_output?: string | null;
      context?: string | null;
    }
  ) =>
    request<TestCase>(`/datasets/${datasetId}/cases`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  importJsonl: (datasetId: number, jsonl_content: string) =>
    request<{ imported_count: number; cases: TestCase[] }>(
      `/datasets/${datasetId}/import-jsonl`,
      {
        method: "POST",
        body: JSON.stringify({ jsonl_content }),
      }
    ),

  listPrompts: () => request<PromptTemplate[]>("/prompts"),
  createPrompt: (payload: {
    slug: string;
    name: string;
    description: string;
    system_prompt: string;
    user_template: string;
    tags: string[];
  }) =>
    request<PromptTemplate>("/prompts", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  previewPrompt: (payload: {
    system_prompt: string;
    user_template: string;
    variables: Record<string, unknown>;
  }) =>
    request<{
      rendered_system: string;
      rendered_user: string;
      extracted_variables: string[];
      missing_variables: string[];
    }>("/prompts/preview", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  listRuns: (datasetId?: number) =>
    request<EvalRunSummary[]>(datasetId ? `/runs?dataset_id=${datasetId}` : "/runs"),
  getRun: (id: number) => request<EvalRunDetail>(`/runs/${id}`),
  createRun: (payload: {
    name: string;
    dataset_id: number;
    prompt_id: number;
    provider: string;
    model: string;
    temperature: number;
    graders?: GraderConfig[];
  }) =>
    request<EvalRunDetail>("/runs", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  deleteRun: (id: number) =>
    request<void>(`/runs/${id}`, { method: "DELETE" }),
  compareRuns: (baselineId: number, candidateId: number) =>
    request<RunComparison>(
      `/runs/compare?baseline_id=${baselineId}&candidate_id=${candidateId}`
    ),
};
