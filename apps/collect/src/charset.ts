// Loads shared/charset.json (copied to apps/collect/charset.json for deploys) and
// derives a romanized hint for every label.
import { readFileSync, existsSync } from "node:fs";
import { fileURLToPath } from "node:url";
import path from "node:path";

export interface CharClass {
  label: string;
  group: string;
  tier: number;
  codepoints: string[];
}

export interface PromptItem {
  id: string; // stable prompt id, e.g. "c:ક" (char) or "w:..." (word, future)
  kind: "char" | "word";
  label: string;
  tier: number;
  group: string;
  display: string; // what to show (signs get a dotted circle carrier)
  hint: string; // romanized hint, e.g. "ka"
}

const here = path.dirname(fileURLToPath(import.meta.url));

export function charsetPath(): string {
  if (process.env.CHARSET_PATH) return process.env.CHARSET_PATH;
  const shared = path.resolve(here, "../../../shared/charset.json");
  if (existsSync(shared)) return shared;
  return path.resolve(here, "../charset.json");
}

export function loadCharset(p = charsetPath()): CharClass[] {
  const raw = JSON.parse(readFileSync(p, "utf8"));
  return (raw.classes as CharClass[]).map((c) => ({
    label: c.label,
    group: c.group,
    tier: c.tier,
    codepoints: c.codepoints,
  }));
}

// --- romanization (simple ISO-15919-ish, friendly to casual readers) ---
const CONS: Record<number, string> = {
  0x0a95: "k", 0x0a96: "kh", 0x0a97: "g", 0x0a98: "gh", 0x0a99: "ṅ",
  0x0a9a: "ch", 0x0a9b: "chh", 0x0a9c: "j", 0x0a9d: "jh", 0x0a9e: "ñ",
  0x0a9f: "ṭ", 0x0aa0: "ṭh", 0x0aa1: "ḍ", 0x0aa2: "ḍh", 0x0aa3: "ṇ",
  0x0aa4: "t", 0x0aa5: "th", 0x0aa6: "d", 0x0aa7: "dh", 0x0aa8: "n",
  0x0aaa: "p", 0x0aab: "ph", 0x0aac: "b", 0x0aad: "bh", 0x0aae: "m",
  0x0aaf: "y", 0x0ab0: "r", 0x0ab2: "l", 0x0ab5: "v", 0x0ab6: "sh",
  0x0ab7: "ṣ", 0x0ab8: "s", 0x0ab9: "h", 0x0ab3: "ḷ",
};
const VOWELS: Record<number, string> = {
  0x0a85: "a", 0x0a86: "ā", 0x0a87: "i", 0x0a88: "ī", 0x0a89: "u", 0x0a8a: "ū",
  0x0a8b: "ṛ", 0x0a8f: "e", 0x0a90: "ai", 0x0a93: "o", 0x0a94: "au",
  0x0a8d: "ê", 0x0a91: "ô",
};
const MATRAS: Record<number, string> = {
  0x0abe: "ā", 0x0abf: "i", 0x0ac0: "ī", 0x0ac1: "u", 0x0ac2: "ū", 0x0ac3: "ṛ",
  0x0ac7: "e", 0x0ac8: "ai", 0x0acb: "o", 0x0acc: "au", 0x0ac5: "ê", 0x0ac9: "ô",
};
const SIGN_NAMES: Record<number, string> = {
  0x0a82: "anusvāra (ṁ)", 0x0a83: "visarga (ḥ)", 0x0acd: "virāma (halant)",
  0x0a81: "candrabindu", 0x0abe: "kāno (ā sign)", 0x0abf: "i sign (hrasva)",
  0x0ac0: "ī sign (dirgha)", 0x0ac1: "u sign", 0x0ac2: "ū sign", 0x0ac3: "ṛ sign",
  0x0ac7: "e sign (matra)", 0x0ac8: "ai sign", 0x0acb: "o sign", 0x0acc: "au sign",
  0x0ac5: "candra e sign", 0x0ac9: "candra o sign",
};
const SYMBOLS: Record<number, string> = { 0x0ad0: "om", 0x0af1: "rupee sign" };
const DIGITS = ["0 (shunya)", "1 (ek)", "2 (be)", "3 (tran)", "4 (chaar)", "5 (paanch)", "6 (chha)", "7 (saat)", "8 (aath)", "9 (nav)"];

export function romanize(c: CharClass): string {
  const cps = [...c.label].map((ch) => ch.codePointAt(0)!);
  if (c.group === "digit") return DIGITS[cps[0] - 0x0ae6] ?? "";
  if (c.group === "sign") return SIGN_NAMES[cps[0]] ?? "";
  if (c.group === "symbol") return SYMBOLS[cps[0]] ?? "";
  let out = "";
  let pendingA = false;
  for (let i = 0; i < cps.length; i++) {
    const cp = cps[i];
    if (CONS[cp] !== undefined) {
      out += CONS[cp];
      pendingA = true;
    } else if (cp === 0x0acd) {
      pendingA = false; // virama: kill inherent vowel
    } else if (MATRAS[cp] !== undefined) {
      out += MATRAS[cp];
      pendingA = false;
    } else if (VOWELS[cp] !== undefined) {
      out += VOWELS[cp];
      pendingA = false;
    } else if (cp === 0x0a82 || cp === 0x0a83) {
      if (pendingA) out += "a";
      pendingA = false;
      out += cp === 0x0a82 ? "ṁ" : "ḥ";
    }
  }
  if (pendingA) out += "a";
  return out;
}

export function displayFor(c: CharClass): string {
  // Combining signs need a carrier to render visibly.
  return c.group === "sign" ? "◌" + c.label : c.label;
}

export function buildPrompts(classes: CharClass[]): PromptItem[] {
  return classes.map((c) => ({
    id: "c:" + c.label,
    kind: "char" as const,
    label: c.label,
    tier: c.tier,
    group: c.group,
    display: displayFor(c),
    hint: romanize(c),
  }));
}
