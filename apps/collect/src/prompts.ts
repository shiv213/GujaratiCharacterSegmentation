// Prompt selection: weighted toward labels with the fewest collected samples,
// with more tier-1 (standalone glyph) prompts for new writers, no immediate repeats.
import type { PromptItem } from "./charset.ts";

export interface SelectOptions {
  n: number;
  counts: Map<string, number>; // label -> collected (non-test) samples
  writerSamples: number; // how many samples this writer already submitted
  recent: Set<string>; // labels to avoid (writer's recent prompts)
  rng?: () => number;
  /** Share of "word" prompts. Hook for later; words list is empty for now. */
  wordShare?: number;
  words?: PromptItem[];
}

/** Probability that a prompt is drawn from tier 1, by writer experience. */
export function tier1Share(writerSamples: number): number {
  if (writerSamples < 20) return 0.7; // new writers: mostly simple standalone glyphs
  if (writerSamples < 60) return 0.45;
  return 0.25; // tier 1 is 81/499 ≈ 16% of labels; keep it over-represented
}

/** Weight for a label inside its tier: steeply favors under-collected labels. */
export function deficitWeight(count: number, minCountInTier: number): number {
  const deficit = Math.max(0, count - minCountInTier);
  return 1 / Math.pow(1 + deficit, 1.5);
}

function weightedPick<T>(items: T[], weights: number[], rng: () => number): number {
  let total = 0;
  for (const w of weights) total += w;
  if (total <= 0) return Math.floor(rng() * items.length);
  let r = rng() * total;
  for (let i = 0; i < items.length; i++) {
    r -= weights[i];
    if (r < 0) return i;
  }
  return items.length - 1;
}

export function selectPrompts(all: PromptItem[], opts: SelectOptions): PromptItem[] {
  const rng = opts.rng ?? Math.random;
  const n = Math.max(1, Math.min(50, opts.n));
  const byTier = new Map<number, PromptItem[]>();
  for (const p of all) {
    const arr = byTier.get(p.tier) ?? [];
    arr.push(p);
    byTier.set(p.tier, arr);
  }
  const used = new Set<string>(opts.recent);
  const out: PromptItem[] = [];
  const p1 = tier1Share(opts.writerSamples);
  const wordShare = opts.words && opts.words.length ? (opts.wordShare ?? 0) : 0;

  for (let k = 0; k < n; k++) {
    if (wordShare > 0 && rng() < wordShare) {
      const pool = opts.words!.filter((w) => !used.has(w.label));
      if (pool.length) {
        const w = pool[Math.floor(rng() * pool.length)];
        out.push(w);
        used.add(w.label);
        continue;
      }
    }
    const wantTier = rng() < p1 ? 1 : 2;
    let pool = (byTier.get(wantTier) ?? []).filter((p) => !used.has(p.label));
    if (!pool.length) pool = all.filter((p) => !used.has(p.label));
    if (!pool.length) {
      // Everything was recently used (tiny charset): allow repeats except the previous one.
      const prev = out.length ? out[out.length - 1].label : undefined;
      pool = all.filter((p) => p.label !== prev);
      if (!pool.length) pool = all;
    }
    let min = Infinity;
    for (const p of pool) min = Math.min(min, opts.counts.get(p.label) ?? 0);
    const weights = pool.map((p) => deficitWeight(opts.counts.get(p.label) ?? 0, min));
    const pick = pool[weightedPick(pool, weights, rng)];
    out.push(pick);
    used.add(pick.label);
  }
  return out;
}

/** Deterministic PRNG for tests. */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
