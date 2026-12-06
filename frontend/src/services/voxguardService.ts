export type Decision = 'PASS' | 'ESCALATE' | 'BREACH';

export type HealthResponse = {
  status: string;
  database: string;
  policy_versions_loaded: string[];
  detail?: string | null;
};

export type MetricsResponse = {
  total_audits: number;
  pass_count: number;
  escalate_count: number;
  breach_count: number;
  rejected_count: number;
  total_violations: number;
  total_escalation_signals: number;
  avg_latency_ms: number;
  p95_latency_ms: number;
  policy_versions_count: number;
};

export type CallAuditListItem = {
  call_id: string;
  policy_version: string;
  policy_sha256: string;
  final_decision: Decision;
  highest_severity: string | null;
  hard_invariant_breached: boolean;
  findings_count: number;
  max_risk_score: number | null;
  processing_latency_ms: number;
  audited_at_utc: string;
  evidence_digest_sha256: string;
};

export type PaginatedAuditsResponse = {
  items: CallAuditListItem[];
  total: number;
  limit: number;
  offset: number;
};

export type ViolationEvidence = {
  evidence_kind: 'VIOLATION' | 'ESCALATION_SIGNAL';
  rule_id: string;
  rule_name: string;
  category: string;
  severity: 'LOW' | 'MEDIUM' | 'HIGH' | 'CRITICAL';
  source: string;
  is_hard_invariant: boolean;
  turn_index: number | null;
  turn_id: string | null;
  related_turn_indices: number[];
  speaker: 'AGENT' | 'BORROWER' | 'SYSTEM' | null;
  matched_excerpt: string;
  redacted: boolean;
  rationale: string;
  expected_value: string | null;
  observed_value: string | null;
  confidence: number;
};

export type TurnEvaluation = {
  turn_index: number;
  fsm_state_after: string;
  semantic_risk_score: number | null;
  semantic_label: string | null;
  decision: Decision;
  evidences: ViolationEvidence[];
};

export type FSMTransitionRecord = {
  turn_index: number;
  from_state: string;
  to_state: string;
  trigger_event: string;
  valid: boolean;
  note: string | null;
};

export type SemanticCalibrationInfo = {
  model_version: string;
  max_risk_score: number | null;
  mean_risk_score: number | null;
  escalation_band: [number, number];
  escalated_turn_indices: number[];
};

export type CallAuditResult = {
  call_id: string;
  policy_version: string;
  policy_sha256: string;
  final_decision: Decision;
  highest_severity: string | null;
  hard_invariant_breached: boolean;
  escalation_reasons: string[];
  evidences: ViolationEvidence[];
  fsm_trace: FSMTransitionRecord[];
  turn_evaluations: TurnEvaluation[];
  semantic_summary: SemanticCalibrationInfo;
  processing_latency_ms: number;
  audited_at_utc: string;
  evidence_digest_sha256: string;
};

export type ViolationListItem = {
  call_id: string;
  policy_version: string;
  rule_id: string;
  rule_name: string;
  category: string;
  severity: string;
  evidence_kind: 'VIOLATION' | 'ESCALATION_SIGNAL';
  source: string;
  is_hard_invariant: boolean;
  turn_index: number | null;
  matched_excerpt: string;
  redacted: boolean;
  rationale: string;
  confidence: number;
};

export type PolicyRuleSummary = {
  rule_id: string;
  name: string;
  category: string;
  layer: string;
  severity: string;
  description: string;
};

export type PolicyVersionItem = {
  policy_version: string;
  policy_sha256: string;
  effective_date: string;
  regulatory_framework: string;
  created_at_utc: string;
  rules_count?: number;
  rules?: PolicyRuleSummary[];
};

export class ApiError extends Error {
  status: number;
  constructor(message: string, status: number) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
  }
}

export const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL ?? '').replace(/\/$/, '');

async function apiFetch<T>(path: string, signal?: AbortSignal): Promise<T> {
  const url = `${API_BASE_URL}${path}`;
  let response: Response;
  try {
    response = await fetch(url, {
      method: 'GET',
      headers: { Accept: 'application/json' },
      signal,
    });
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') {
      throw err;
    }
    throw new ApiError(
      `Unable to reach VoxGuard API at ${url || 'same-origin'}. Ensure FastAPI and PostgreSQL are running.`,
      0,
    );
  }

  if (!response.ok) {
    let detail = `HTTP ${response.status}`;
    try {
      const body = (await response.json()) as { message?: string; detail?: string };
      detail = body.message ?? body.detail ?? detail;
    } catch {
      // ignore non-JSON error body
    }
    throw new ApiError(detail, response.status);
  }

  return (await response.json()) as T;
}

export async function fetchHealth(signal?: AbortSignal): Promise<HealthResponse> {
  const url = `${API_BASE_URL}/health`;
  const response = await fetch(url, { headers: { Accept: 'application/json' }, signal });
  const data = (await response.json()) as HealthResponse;
  if (!response.ok && response.status !== 503) {
    throw new ApiError(data.detail ?? `Health check failed (${response.status})`, response.status);
  }
  return data;
}

export function fetchMetrics(signal?: AbortSignal): Promise<MetricsResponse> {
  return apiFetch<MetricsResponse>('/metrics', signal);
}

export function fetchCallAudits(
  params: {
    decision?: string;
    policyVersion?: string;
    q?: string;
    limit?: number;
    offset?: number;
  },
  signal?: AbortSignal,
): Promise<PaginatedAuditsResponse> {
  const qs = new URLSearchParams();
  if (params.decision && params.decision !== 'All decisions') qs.set('decision', params.decision);
  if (params.policyVersion) qs.set('policy_version', params.policyVersion);
  if (params.q?.trim()) qs.set('q', params.q.trim());
  qs.set('limit', String(params.limit ?? 20));
  qs.set('offset', String(params.offset ?? 0));
  return apiFetch<PaginatedAuditsResponse>(`/audit?${qs.toString()}`, signal);
}

export function fetchCallAuditDetail(
  callId: string,
  policyVersion?: string,
  signal?: AbortSignal,
): Promise<CallAuditResult> {
  const qs = policyVersion ? `?policy_version=${encodeURIComponent(policyVersion)}` : '';
  return apiFetch<CallAuditResult>(`/audit/${encodeURIComponent(callId)}${qs}`, signal);
}

export function fetchViolations(
  params: {
    policyVersion?: string;
    severity?: string;
    ruleId?: string;
    evidenceKind?: string;
    limit?: number;
    offset?: number;
  },
  signal?: AbortSignal,
): Promise<ViolationListItem[]> {
  const qs = new URLSearchParams();
  if (params.policyVersion && params.policyVersion !== 'All policies') {
    qs.set('policy_version', params.policyVersion);
  }
  if (params.severity && params.severity !== 'All severities') {
    qs.set('severity', params.severity);
  }
  if (params.ruleId) qs.set('rule_id', params.ruleId);
  if (params.evidenceKind && params.evidenceKind !== 'All') {
    qs.set('evidence_kind', params.evidenceKind);
  }
  qs.set('limit', String(params.limit ?? 200));
  qs.set('offset', String(params.offset ?? 0));
  return apiFetch<ViolationListItem[]>(`/violations?${qs.toString()}`, signal);
}

export function fetchPolicies(signal?: AbortSignal): Promise<PolicyVersionItem[]> {
  return apiFetch<PolicyVersionItem[]>('/policies', signal);
}

export function formatUtcDateTime(iso: string): string {
  const parsed = new Date(iso);
  if (Number.isNaN(parsed.getTime())) return iso;
  return new Intl.DateTimeFormat(undefined, {
    month: 'short',
    day: '2-digit',
    year: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  }).format(parsed);
}

export function formatShortTime(iso: string): string {
  const parsed = new Date(iso);
  if (Number.isNaN(parsed.getTime())) return iso;
  return new Intl.DateTimeFormat(undefined, {
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
  }).format(parsed);
}
