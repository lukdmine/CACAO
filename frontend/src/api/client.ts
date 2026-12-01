const DEFAULT_API_PORT = 8003;

// An explicit VITE_API_BASE always wins. A production build is served by the backend
// itself (api/__init__.py mounts frontend/dist), so the API is this page's own origin,
// whatever port the server was started on. Under the Vite dev server the backend is
// assumed to sit on DEFAULT_API_PORT of whatever host served this page. Hardcoding 127.0.0.1 breaks as
// soon as the page is opened over a LAN or WSL address, because the browser then has
// to cross from a private origin into loopback — which Chrome's local-network rules
// and VPN loopback interception both refuse.
function resolveApiBase(): string {
    const configured = import.meta.env.VITE_API_BASE;
    if (configured) return configured;
    if (typeof window === 'undefined') return `http://127.0.0.1:${DEFAULT_API_PORT}`;
    // BASE_URL carries the path a proxy mounts the app under ("/cacao/"), or "/".
    if (import.meta.env.PROD) return window.location.origin + import.meta.env.BASE_URL.replace(/\/$/, '');
    const { protocol, hostname } = window.location;
    return `${protocol}//${hostname}:${DEFAULT_API_PORT}`;
}

const API_BASE = resolveApiBase();

// The one place a non-2xx becomes an Error, so a status-specific message or
// FastAPI's `detail` field only has to be unpacked once.
export class ApiError extends Error {
    status: number;
    // FastAPI's `detail` when the body carried one: a sentence fit to show the user.
    detail: string | null;
    constructor(status: number, body: string) {
        super(`API ${status}: ${body}`);
        this.status = status;
        let detail: string | null = null;
        try {
            const parsed = JSON.parse(body);
            if (typeof parsed?.detail === 'string') detail = parsed.detail;
        } catch { /* not JSON */ }
        this.detail = detail;
    }
}

/** What to show for a failed call: the server's own sentence when it sent one. */
export function errorMessage(e: unknown, fallback: string): string {
    if (e instanceof ApiError && e.detail) return e.detail;
    return fallback;
}

// The auth store registers itself here (it imports this module, so the dependency
// cannot run the other way). Called on any 401: the session ended or never existed.
let onUnauthorized: (() => void) | null = null;
export function setUnauthorizedHandler(handler: () => void) {
    onUnauthorized = handler;
}

async function throwIfNotOk(res: Response): Promise<void> {
    if (res.ok) return;
    const body = await res.text();
    if (res.status === 401 && !res.url.includes('/api/auth/')) onUnauthorized?.();
    throw new ApiError(res.status, body);
}

/**
 * Typed fetch wrapper for the backend API.
 */
export async function apiFetch<T>(path: string, options?: RequestInit): Promise<T> {
    const res = await fetch(`${API_BASE}${path}`, {
        // The session cookie. Same-origin in a production build; the dev server is a
        // different origin (port), where the cookie is only sent when asked for.
        credentials: 'include',
        ...options,
        headers: {
            'Content-Type': 'application/json',
            ...options?.headers,
        },
    });
    await throwIfNotOk(res);
    return res.json();
}

// --- Problem endpoints ---

export interface ProblemsResponse {
    problems: Array<{
        name: string;
        status: string;
        description: string;
    }>;
    llm_model?: string;
    llm_provider?: string;
}

export async function fetchProblems(): Promise<ProblemsResponse> {
    return apiFetch<ProblemsResponse>('/api/problems');
}

export interface InputFileStatus {
    file_name: string;
    exists: boolean;
    bytes: number | null;
}

export interface ProblemDetailResponse {
    name: string;
    config: Record<string, unknown>;
    ref_kernel: string;
    ref_cpu: string;
    ref_python: string;
    // The structured boundary spec, not the generated inputs.hpp. Edit reloads this;
    // it never reconstructs form state from C++. Null for a problem with no inputs.yaml.
    inputs: InputsSpec | null;
    // Upload status per init=file buffer (by buffer name); empty for problems without.
    input_files: Record<string, InputFileStatus>;
    // Every binary under inputs/, by path relative to it -> bytes. The case editor
    // checks a typed file name against this, so it can answer for a name that is not
    // saved yet and for a case problem.yaml has never seen.
    inputs_dir_files: Record<string, number>;
    has_output: boolean;
}

export async function fetchProblemDetail(name: string): Promise<ProblemDetailResponse> {
    return apiFetch<ProblemDetailResponse>(`/api/problems/${name}/detail`);
}

/**
 * Upload a buffer's binary for init=file. Raw body (no multipart): the file IS the
 * body. The server derives file_name from the saved spec and checks the byte count
 * against size * sizeof(dtype) — call it AFTER saving the problem.
 *
 * `caseName` targets one of problem.yaml's cases: the destination becomes that case's
 * `files` override and the byte count is checked against that case's scalars. Both
 * come from the case — so the case's override must be SAVED before the upload, or the
 * bytes land on the declared file_name and overwrite the shared binary.
 */
export async function uploadProblemInput(
    name: string,
    buffer: string,
    file: File,
    caseName?: string,
) {
    const q = caseName ? `?case=${encodeURIComponent(caseName)}` : '';
    const res = await fetch(
        `${API_BASE}/api/problems/${name}/inputs/${encodeURIComponent(buffer)}${q}`,
        { method: 'POST', credentials: 'include', headers: { 'Content-Type': 'application/octet-stream' }, body: file },
    );
    await throwIfNotOk(res);
    return res.json() as Promise<{ status: string; buffer: string; file_name: string; bytes: number }>;
}

// --- Tree endpoint ---

import type { TreeNode, TokenUsage, IterationDetail, FinalizeManifest } from '@/api/types.generated';

// The light view of output/finalize/finalize.json that the tree payload carries
// (api/tree.py:_finalize_summary). The full manifest comes from fetchFinalize.
export interface FinalizeSummary {
    status: FinalizeManifest['status'];
    attempt: number;
    finalists: Array<{
        name: string;
        source_branch: string;
        reported: 'source' | 'finalized';
        stages: Record<string, string>;
    }>;
}

export interface TreeResponse {
    nodes: TreeNode[];
    running: boolean;
    llm_model?: string;
    llm_provider?: string;
    token_usage?: TokenUsage | null;
    finalize?: FinalizeSummary | null;
}

/**
 * A conditional GET result. `data: null` means the server answered 304 — the
 * resource is byte-identical to the etag we sent, so the caller should leave
 * its existing copy (and the React tree hanging off it) untouched.
 */
export interface Conditional<T> {
    data: T | null;
    etag: string | null;
}

async function apiFetchConditional<T>(path: string, etag: string | null): Promise<Conditional<T>> {
    const res = await fetch(`${API_BASE}${path}`, {
        credentials: 'include',
        headers: etag ? { 'If-None-Match': etag } : undefined,
    });
    if (res.status === 304) {
        return { data: null, etag };
    }
    await throwIfNotOk(res);
    // Null when the backend is reached through something that strips ETag —
    // the caller then simply polls unconditionally, which is the old behaviour.
    return { data: (await res.json()) as T, etag: res.headers.get('ETag') };
}

export function fetchTreeConditional(problemName: string, etag: string | null) {
    return apiFetchConditional<TreeResponse>(`/api/problems/${problemName}/tree`, etag);
}

/**
 * Full work products for one iteration — the fields the tree omits.
 */
/**
 * The phase-1 analysis of the problem and its reference kernel. `analysis: null`
 * means the run has not produced it yet — a state, not an error.
 */
export function fetchAnalysis(problemName: string, etag: string | null) {
    return apiFetchConditional<{ analysis: string | null }>(
        `/api/problems/${problemName}/analysis`,
        etag,
    );
}

export function fetchIteration(
    problemName: string,
    branchId: string,
    iterNum: number,
    etag: string | null,
) {
    return apiFetchConditional<IterationDetail>(
        `/api/problems/${problemName}/branches/${branchId}/iterations/${iterNum}`,
        etag,
    );
}

// --- Create Problem ---

// The correctness oracle a kernel is validated against.
export type ReferenceType = 'cuda' | 'cpu_c' | 'python';

// host    -> inline constexpr in inputs.hpp (sizes the generators)
// define  -> -D macro for NVRTC (compile-time constant inside the kernels; UPPERCASE name)
// runtime -> AddArgumentScalar, and the scalar joins the reference-signature boundary
export type Placement = 'host' | 'define' | 'runtime';

export interface ScalarSpec {
    kind: 'scalar';
    name: string;
    dtype: 'int' | 'float';
    value: number;
    placements: Placement[];
}

// Buffers may additionally be 'half' (IEEE binary16). Scalars may not: a half -D macro
// has no sensible meaning. Host-side a half buffer is half_float::half (KTT vendors it);
// the kernel spells the same two bytes __half and includes <cuda_fp16.h>.
export type BufferDtype = 'int' | 'float' | 'half';

export interface BufferSpec {
    kind: 'buffer';
    name: string;
    dtype: BufferDtype;
    size: string;                      // C++ expression over host-const scalars
    access: 'read' | 'write' | 'readwrite';
    init: 'random' | 'zeros' | 'custom' | 'file';
    min?: number | null;               // random only
    max?: number | null;               // random only
    body?: string | null;              // custom only: verbatim C++ returning std::vector<dtype>
    file_name?: string | null;         // file only: binary in problems/<slug>/inputs/
    validate: boolean;                 // checked against the reference; at least one buffer
}

export type ArgSpec = ScalarSpec | BufferSpec;

// `args` is ORDERED: its order is the reference kernel's signature. Buffers, plus
// scalars carrying the `runtime` placement, form the boundary passed to the reference.
export interface InputsSpec {
    headers: string[];
    shared_setup: string;
    args: ArgSpec[];
}

export interface ForbidRule {
    pattern: string;
    reason: string;
}

export interface RulesSpec {
    text: string[];
    forbid: ForbidRule[];
}

/** One named instantiation of the declared inputs — problem.yaml's `cases:` block.
 *
 * Every case is compiled, validated and tuned each iteration against the same
 * kernels.cu, and each gets its own tuned configuration. `scalars` keys must name a
 * scalar declared in inputs.yaml and `files` keys an init=file buffer; the backend
 * rejects anything else rather than ignoring it. cases[0] is the primary: the display
 * anchor, the shape NCU profiles, and the one whose baseline is the flat
 * reference_time_us. */
export interface CaseSpec {
    name: string;
    scalars: Record<string, number>;
    files: Record<string, string>;
    /** Falls back to tuning.duration_s. A tail case exists to catch a correctness bug
     *  rather than to find an optimum, so a shorter budget is normal here. */
    duration_s?: number | null;
}

export interface CreateProblemData {
    slug: string;
    name: string;
    description: string;
    gpu: {
        index: number;
    };
    tuning?: {
        duration_s: number;
    };
    // Constraints on what a kernel may do. `forbid` patterns are checked before the
    // compiler and fail the iteration; see utils/rules.py.
    rules?: RulesSpec;
    // Input cases. Omitting the field entirely PRESERVES whatever problem.yaml already
    // declares; an empty array clears them. This dialog always sends the full list it
    // loaded, so an edit round-trips; the preserve behaviour is the safety net for any
    // client that does not know about cases.
    cases?: CaseSpec[];
    // All three run. They differ in what the reference receives:
    //   cuda   — a kernel over the boundary (buffers + runtime scalars), bound by position
    //   cpu_c  — a C function taking every buffer as a pointer, scalars as -D macros
    //   python — def f(scalars, buffers), dicts keyed by name; order does not apply
    // block_* is cuda-only: the host references have no launch geometry.
    reference_type: ReferenceType;
    ref_function: string;
    ref_block_x: number;
    ref_block_y: number;
    ref_block_z: number;
    ref_kernel_code: string;
    ref_cpu_code: string;
    ref_python_code: string;
    inputs: InputsSpec;
    // OpenCL: grid is total work-items. CUDA: grid is the number of blocks.
    global_size_type: 'cuda' | 'opencl';
    grid_x: string;
    grid_y: string;
    grid_z: string;
    tolerance: number;
}

interface SaveProblemResponse {
    status: string;
    name: string;
    path: string;
    // Boundary/reference-signature mismatches. Reported, never blocking — arguments bind
    // by position, so a wrong order silently validates against garbage.
    warnings: string[];
}

export async function createProblem(data: CreateProblemData) {
    return apiFetch<SaveProblemResponse>('/api/problems', {
        method: 'POST',
        body: JSON.stringify(data),
    });
}

export async function updateProblem(name: string, data: CreateProblemData) {
    return apiFetch<SaveProblemResponse>(`/api/problems/${name}`, {
        method: 'PUT',
        body: JSON.stringify(data),
    });
}

/** Render inputs.hpp for a spec without saving — one generator, shared with the backend.
 *  The reference shapes the output: cpu_c gets an extern "C" declaration and a
 *  SetReferenceComputation per validated buffer; python gets a lambda that shells out
 *  to the runner. */
export async function previewInputs(
    inputs: InputsSpec,
    reference_type: ReferenceType,
    ref_function: string,
) {
    return apiFetch<{ inputs_hpp: string }>('/api/problems/preview-inputs', {
        method: 'POST',
        body: JSON.stringify({ inputs, reference_type, ref_function: ref_function || 'reference' }),
    });
}

export async function deleteProblem(name: string) {
    return apiFetch<{ status: string; name: string }>(`/api/problems/${name}`, {
        method: 'DELETE',
    });
}

export async function cloneProblem(name: string, newName: string) {
    return apiFetch<{ status: string; name: string; source: string }>(
        `/api/problems/${name}/clone`,
        { method: 'POST', body: JSON.stringify({ new_name: newName }) },
    );
}

// --- Run / Resume ---

export interface RunConfig {
    max_iter?: number;
    max_depth?: number;
    path_budget?: number;
    timeout?: number;
    model?: string;
    provider?: string;
}

export async function runProblem(name: string, config?: RunConfig) {
    return apiFetch(`/api/problems/${name}/run`, {
        method: 'POST',
        body: JSON.stringify(config ?? {}),
    });
}

export async function resumeProblem(name: string, config?: RunConfig) {
    return apiFetch(`/api/problems/${name}/resume`, {
        method: 'POST',
        body: JSON.stringify(config ?? {}),
    });
}

export type FinalizeState =
    | 'not_run' | 'finalizing' | 'up_to_date' | 'stale' | 'failed' | 'stopped';

export interface FinalizeResponse {
    state: FinalizeState;
    manifest: FinalizeManifest | null;
    overview_markdown: string | null;
}

export async function finalizeProblem(name: string, config?: RunConfig) {
    return apiFetch(`/api/problems/${name}/finalize`, {
        method: 'POST',
        body: JSON.stringify(config ?? {}),
    });
}

export async function fetchFinalize(name: string): Promise<FinalizeResponse> {
    return apiFetch<FinalizeResponse>(`/api/problems/${name}/finalize`);
}

// --- Models ---

export interface ModelsResponse {
    [provider: string]: {
        default: string;
        available: string[];
    };
}

export async function fetchModels(): Promise<ModelsResponse> {
    return apiFetch<ModelsResponse>('/api/models');
}

// --- Stop ---

export async function stopProblem(name: string) {
    return apiFetch(`/api/problems/${name}/stop`, {
        method: 'POST',
    });
}

export interface LogsResponse {
    log: string;
    lines: number;
    truncated: boolean;
}

export async function fetchLogs(name: string, tail = 500): Promise<LogsResponse> {
    return apiFetch<LogsResponse>(`/api/problems/${name}/logs?tail=${tail}`);
}

// --- GPU ---

export interface GpuDevice {
    index: number;
    name?: string;
    model?: string;
    total_memory_mb?: number;
    free_memory_mb?: number;
    compute_capability?: string;
    sm_count?: number;
}

export async function fetchGpuDevices() {
    return apiFetch<{ devices: GpuDevice[] }>('/api/gpu/devices');
}

// --- Branch Control ---

export async function stopBranch(problem: string, branchId: string) {
    return apiFetch<{ status: string; branch: string }>(
        `/api/problems/${problem}/branches/${branchId}/stop`,
        { method: 'POST' },
    );
}

export async function resumeBranch(problem: string, branchId: string) {
    return apiFetch<{ status: string; branch: string }>(
        `/api/problems/${problem}/branches/${branchId}/resume`,
        { method: 'POST' },
    );
}

export async function messageBranch(problem: string, branchId: string, content: string) {
    return apiFetch<{ status: string; branch: string }>(
        `/api/problems/${problem}/branches/${branchId}/message`,
        { method: 'POST', body: JSON.stringify({ content }) },
    );
}

export async function changeDecision(
    problem: string,
    branchId: string,
    targetIter: number,
    content?: string,
) {
    return apiFetch<{ status: string; branch: string; to_iter: number }>(
        `/api/problems/${problem}/branches/${branchId}/change-decision`,
        { method: 'POST', body: JSON.stringify({ target_iter: targetIter, content }) },
    );
}

export async function configureBranch(
    problem: string,
    branchId: string,
    config: { max_iter?: number },
) {
    return apiFetch<{ status: string; branch: string }>(
        `/api/problems/${problem}/branches/${branchId}/config`,
        { method: 'POST', body: JSON.stringify(config) },
    );
}

export async function deleteBranch(problem: string, branchId: string) {
    return apiFetch<{ status: string; branch: string }>(
        `/api/problems/${problem}/branches/${branchId}`,
        { method: 'DELETE' },
    );
}
