// Validation for the canonical sample format (shared/STROKE_FORMAT.md, "gujhw.sample.v1").

export const SCHEMA_ID = "gujhw.sample.v1";
export const MAX_BODY_BYTES = 200 * 1024;
export const MAX_BATCH = 25;
export const LIMITS = {
  maxStrokes: 64,
  maxPointsPerStroke: 3000,
  maxPointsTotal: 8000,
  maxCanvas: 4096,
  maxDurationMs: 10 * 60 * 1000,
};

const UUID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
const POINTER_TYPES = new Set(["touch", "pen", "mouse", "unknown"]);
const SOURCES = new Set(["web", "try", "ios", "android"]);

export type Point = [number, number, number, number | null];

export interface Sample {
  schema: string;
  id: string;
  kind: "char" | "word";
  label: string;
  codepoints: string[];
  prompt_id: string | null;
  strokes: Point[][];
  canvas: { width: number; height: number; dpr: number | null };
  pointer_type: string;
  prompted_at: string | null;
  created_at: string;
  writer_id: string;
  session_id: string | null;
  source: string;
  client: { ua_family: string | null; device_class: string | null; app_version: string | null };
  is_test: boolean;
  /** Only for source="try": what the model predicted before the user confirmed the label. */
  prediction?: { model_version: string; top: [string, number][] };
}

export type ValidationResult = { ok: true; sample: Sample } | { ok: false; error: string };

const isObj = (v: unknown): v is Record<string, unknown> =>
  typeof v === "object" && v !== null && !Array.isArray(v);
const isNum = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);
const r1 = (v: number) => Math.round(v * 10) / 10;
const r2 = (v: number) => Math.round(v * 100) / 100;

function shortStr(v: unknown, max: number): string | null {
  if (typeof v !== "string") return null;
  const s = v.replace(/[^\p{L}\p{N} ._\-/()]/gu, "").slice(0, max).trim();
  return s || null;
}

function isoOrNull(v: unknown): string | null {
  if (typeof v !== "string" || v.length > 40) return null;
  const t = Date.parse(v);
  if (Number.isNaN(t)) return null;
  return new Date(t).toISOString();
}

export function codepointsOf(label: string): string[] {
  return [...label].map((ch) => "U+" + ch.codePointAt(0)!.toString(16).toUpperCase().padStart(4, "0"));
}

/**
 * Validate and normalize one sample. `knownLabels` restricts labels to the charset
 * (plus any word prompts). Coordinates are rounded to 0.1 px, t to 1 ms, pressure to 0.01.
 */
export function validateSample(input: unknown, knownLabels: Set<string>): ValidationResult {
  if (!isObj(input)) return { ok: false, error: "sample must be an object" };
  const s = input;
  if (s.schema !== undefined && s.schema !== SCHEMA_ID) return { ok: false, error: "unsupported schema" };
  if (typeof s.id !== "string" || !UUID_RE.test(s.id)) return { ok: false, error: "id must be a UUID" };
  if (typeof s.writer_id !== "string" || !UUID_RE.test(s.writer_id))
    return { ok: false, error: "writer_id must be a UUID" };
  if (s.session_id !== undefined && s.session_id !== null && (typeof s.session_id !== "string" || !UUID_RE.test(s.session_id)))
    return { ok: false, error: "session_id must be a UUID" };
  if (typeof s.label !== "string" || !knownLabels.has(s.label)) return { ok: false, error: "unknown label" };
  const kind = s.kind === undefined ? "char" : s.kind;
  if (kind !== "char" && kind !== "word") return { ok: false, error: "bad kind" };

  if (!isObj(s.canvas)) return { ok: false, error: "canvas required" };
  const { width, height, dpr } = s.canvas;
  if (!isNum(width) || !isNum(height) || width < 32 || height < 32 || width > LIMITS.maxCanvas || height > LIMITS.maxCanvas)
    return { ok: false, error: "bad canvas size" };
  if (dpr !== undefined && dpr !== null && (!isNum(dpr) || dpr <= 0 || dpr > 8)) return { ok: false, error: "bad dpr" };

  if (!Array.isArray(s.strokes) || s.strokes.length < 1 || s.strokes.length > LIMITS.maxStrokes)
    return { ok: false, error: "strokes must be 1..64 arrays" };
  let total = 0;
  const strokes: Point[][] = [];
  const marginX = width * 0.5, marginY = height * 0.5;
  for (const st of s.strokes) {
    if (!Array.isArray(st) || st.length < 1 || st.length > LIMITS.maxPointsPerStroke)
      return { ok: false, error: "each stroke needs 1..3000 points" };
    total += st.length;
    if (total > LIMITS.maxPointsTotal) return { ok: false, error: "too many points" };
    const out: Point[] = [];
    for (const p of st) {
      if (!Array.isArray(p) || p.length < 3 || p.length > 4) return { ok: false, error: "point must be [x,y,t(,p)]" };
      const [x, y, t, pr] = p;
      if (!isNum(x) || !isNum(y) || !isNum(t)) return { ok: false, error: "non-numeric point" };
      if (x < -marginX || x > width + marginX || y < -marginY || y > height + marginY)
        return { ok: false, error: "point outside canvas" };
      if (t < 0 || t > LIMITS.maxDurationMs) return { ok: false, error: "bad timestamp" };
      let pressure: number | null = null;
      if (pr !== undefined && pr !== null) {
        if (!isNum(pr) || pr < 0 || pr > 1) return { ok: false, error: "bad pressure" };
        pressure = r2(pr);
      }
      out.push([r1(x), r1(y), Math.round(t), pressure]);
    }
    strokes.push(out);
  }

  const pointerType = typeof s.pointer_type === "string" && POINTER_TYPES.has(s.pointer_type) ? s.pointer_type : "unknown";
  const source = typeof s.source === "string" && SOURCES.has(s.source) ? s.source : "web";
  const client = isObj(s.client) ? s.client : {};
  const createdAt = isoOrNull(s.created_at);
  if (!createdAt) return { ok: false, error: "created_at must be ISO-8601" };
  let prediction: Sample["prediction"];
  if (s.prediction !== undefined && s.prediction !== null) {
    const pr = s.prediction;
    if (!isObj(pr) || typeof pr.model_version !== "string" || pr.model_version.length > 32 || !Array.isArray(pr.top) || pr.top.length > 10)
      return { ok: false, error: "bad prediction" };
    const top: [string, number][] = [];
    for (const e of pr.top) {
      if (!Array.isArray(e) || e.length !== 2 || typeof e[0] !== "string" || !knownLabels.has(e[0]) || !isNum(e[1]) || e[1] < 0 || e[1] > 1)
        return { ok: false, error: "bad prediction" };
      top.push([e[0], Math.round(e[1] * 10000) / 10000]);
    }
    prediction = { model_version: pr.model_version.replace(/[^\w.\-]/g, ""), top };
  }
  const cps = codepointsOf(s.label);
  if (s.codepoints !== undefined && JSON.stringify(s.codepoints) !== JSON.stringify(cps))
    return { ok: false, error: "codepoints do not match label" };

  return {
    ok: true,
    sample: {
      schema: SCHEMA_ID,
      id: s.id.toLowerCase(),
      kind,
      label: s.label,
      codepoints: cps,
      prompt_id: typeof s.prompt_id === "string" ? s.prompt_id.slice(0, 64) : null,
      strokes,
      canvas: { width: r1(width), height: r1(height), dpr: isNum(dpr) ? r2(dpr) : null },
      pointer_type: pointerType,
      prompted_at: isoOrNull(s.prompted_at),
      created_at: createdAt,
      writer_id: s.writer_id.toLowerCase(),
      session_id: typeof s.session_id === "string" ? s.session_id.toLowerCase() : null,
      source,
      client: {
        ua_family: shortStr(client.ua_family, 40),
        device_class: shortStr(client.device_class, 16),
        app_version: shortStr(client.app_version, 24),
      },
      is_test: s.is_test === true,
      ...(prediction ? { prediction } : {}),
    },
  };
}

// --- optional anonymous writer profile ---
const PROFILE_ENUMS: Record<string, Set<string>> = {
  native: new Set(["yes", "learning", "no"]),
  handedness: new Set(["right", "left", "both"]),
  age_band: new Set(["<13", "13-17", "18-29", "30-44", "45-59", "60+"]),
  input: new Set(["finger", "stylus", "mouse", "trackpad"]),
};

export function validateProfile(input: unknown): { ok: true; writer_id: string; profile: Record<string, string> } | { ok: false; error: string } {
  if (!isObj(input)) return { ok: false, error: "profile must be an object" };
  if (typeof input.writer_id !== "string" || !UUID_RE.test(input.writer_id)) return { ok: false, error: "writer_id must be a UUID" };
  const profile: Record<string, string> = {};
  for (const [k, allowed] of Object.entries(PROFILE_ENUMS)) {
    const v = input[k];
    if (v === undefined || v === null || v === "") continue;
    if (typeof v !== "string" || !allowed.has(v)) return { ok: false, error: `bad ${k}` };
    profile[k] = v;
  }
  return { ok: true, writer_id: input.writer_id.toLowerCase(), profile };
}

export function isUuid(v: unknown): v is string {
  return typeof v === "string" && UUID_RE.test(v);
}
