export interface PromptTemplate {
  id: number;
  slug: string;
  name: string;
  description: string;
  system_prompt: string;
  user_template: string;
  version: number;
  variables: string[];
  tags: string[];
  created_at: string;
}

export interface TestCase {
  id: number;
  dataset_id: number;
  name: string;
  input_vars: Record<string, unknown>;
  expected_output: string | null;
  expected_schema: Record<string, unknown> | null;
  context: string | null;
  metadata_json: Record<string, unknown>;
  created_at: string;
}

export interface DatasetSummary {
  id: number;
  name: string;
  description: string;
  domain: string;
  tags: string[];
  case_count: number;
  created_at: string;
  updated_at: string;
}

export interface DatasetDetail extends DatasetSummary {
  cases: TestCase[];
}

export interface GraderConfig {
  type: string;
  name?: string;
  weight?: number;
  threshold?: number;
  params?: Record<string, unknown>;
}

export interface GraderScore {
  name: string;
  grader_type: string;
  score: number;
  passed: boolean;
  weight: number;
  threshold: number;
  reason: string;
}

export interface EvalResult {
  id: number;
  run_id: number;
  test_case_id: number;
  test_case_name: string;
  expected_output: string | null;
  rendered_prompt: string;
  actual_output: string;
  passed: boolean;
  overall_score: number;
  grader_scores: GraderScore[];
  latency_ms: number;
  prompt_tokens: number;
  completion_tokens: number;
  cost_usd: number;
  error: string | null;
  created_at: string;
}

export interface EvalRunSummary {
  id: number;
  name: string;
  dataset_id: number;
  dataset_name: string;
  prompt_id: number;
  prompt_name: string;
  prompt_version: number;
  provider: string;
  model: string;
  temperature: number;
  max_tokens: number;
  grader_configs: GraderConfig[];
  status: string;
  total_cases: number;
  passed_cases: number;
  pass_rate: number;
  avg_score: number;
  avg_latency_ms: number;
  p50_latency_ms: number;
  p95_latency_ms: number;
  total_prompt_tokens: number;
  total_completion_tokens: number;
  total_cost_usd: number;
  error_message: string | null;
  created_at: string;
  completed_at: string | null;
}

export interface EvalRunDetail extends EvalRunSummary {
  results: EvalResult[];
}

export interface CaseDiff {
  test_case_id: number;
  test_case_name: string;
  expected_output: string | null;
  baseline_output: string;
  candidate_output: string;
  baseline_passed: boolean;
  candidate_passed: boolean;
  baseline_score: number;
  candidate_score: number;
  score_delta: number;
  baseline_latency_ms: number;
  candidate_latency_ms: number;
  status: "regression" | "improvement" | "unchanged_pass" | "unchanged_fail";
}

export interface RunComparison {
  baseline: EvalRunSummary;
  candidate: EvalRunSummary;
  pass_rate_delta: number;
  avg_score_delta: number;
  avg_latency_delta_ms: number;
  p95_latency_delta_ms: number;
  cost_delta_usd: number;
  regressions_count: number;
  improvements_count: number;
  unchanged_pass_count: number;
  unchanged_fail_count: number;
  has_regression: boolean;
  missing_candidate_case_ids: number[];
  added_candidate_case_ids: number[];
  baseline_complete: boolean;
  candidate_complete: boolean;
  case_diffs: CaseDiff[];
}

export interface TrendPoint {
  run_id: number;
  name: string;
  model: string;
  dataset: string;
  pass_rate: number;
  avg_score: number;
  p95_latency_ms: number;
  cost_usd: number;
}

export interface DashboardOverview {
  total_datasets: number;
  total_test_cases: number;
  total_prompts: number;
  total_runs: number;
  avg_pass_rate: number;
  total_cost_usd: number;
  avg_p95_latency_ms: number;
  recent_runs: EvalRunSummary[];
  pass_rate_trend: TrendPoint[];
}

export interface ProviderCatalogItem {
  id: string;
  name: string;
  configured: boolean;
  models: string[];
}

export interface GraderCatalogItem {
  type: string;
  category: string;
  label: string;
  description: string;
  default_threshold: number;
}
