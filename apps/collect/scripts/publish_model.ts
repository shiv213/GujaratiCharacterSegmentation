// Publish the repo's current model (../../model) to the /try page and redeploy.
//
//   node scripts/publish_model.ts                 # next version (v0, v1, ...), prune to last 3, railway up
//   node scripts/publish_model.ts --no-deploy     # only update public/models/
//   node scripts/publish_model.ts --model-dir ../../model --keep 3 --version v7
//
// Layout served by the app (versioned dirs are cached immutably by browsers; latest.json is not):
//   public/models/latest.json          -> {version, date, num_classes, metrics, files: {model, labels, meta: {path, sha256, bytes}}}
//   public/models/<version>/model.int8.onnx, labels.json, meta.json
import { createHash } from "node:crypto";
import { copyFileSync, existsSync, mkdirSync, readFileSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { execFileSync } from "node:child_process";
import path from "node:path";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const APP = path.resolve(here, "..");
const MODELS = path.join(APP, "public", "models");

const args = process.argv.slice(2);
const opt = (name: string, dflt?: string) => {
  const i = args.indexOf(name);
  return i >= 0 ? args[i + 1] : dflt;
};
const modelDir = path.resolve(opt("--model-dir", path.resolve(APP, "../../model"))!);
const keep = Number(opt("--keep", "3"));
const deploy = !args.includes("--no-deploy");

const SRC = { model: "gujarati_hw.int8.onnx", labels: "labels.json", meta: "meta.json" };
const DST = { model: "model.int8.onnx", labels: "labels.json", meta: "meta.json" };
for (const f of Object.values(SRC)) if (!existsSync(path.join(modelDir, f))) throw new Error(`missing ${path.join(modelDir, f)}`);

mkdirSync(MODELS, { recursive: true });
const vnum = (v: string) => Number(/^v(\d+)$/.exec(v)?.[1] ?? -1);
const existing = readdirSync(MODELS).filter((d) => vnum(d) >= 0).sort((a, b) => vnum(a) - vnum(b));
const version = opt("--version") ?? `v${existing.length ? vnum(existing[existing.length - 1]) + 1 : 0}`;
if (!/^v\d+$/.test(version)) throw new Error("version must look like v<N>");

const sha = (p: string) => createHash("sha256").update(readFileSync(p)).digest("hex");
// Don't publish an identical model twice.
const latestPath = path.join(MODELS, "latest.json");
if (existsSync(latestPath) && !args.includes("--force")) {
  const latest = JSON.parse(readFileSync(latestPath, "utf8"));
  if (latest.files?.model?.sha256 === sha(path.join(modelDir, SRC.model))) {
    console.log(`model unchanged (already published as ${latest.version}); use --force to republish`);
    process.exit(0);
  }
}

const out = path.join(MODELS, version);
mkdirSync(out, { recursive: true });
const files: Record<string, { path: string; sha256: string; bytes: number }> = {};
for (const k of Object.keys(SRC) as (keyof typeof SRC)[]) {
  const dst = path.join(out, DST[k]);
  copyFileSync(path.join(modelDir, SRC[k]), dst);
  files[k] = { path: `/models/${version}/${DST[k]}`, sha256: sha(dst), bytes: readFileSync(dst).length };
}
const meta = JSON.parse(readFileSync(path.join(out, "meta.json"), "utf8"));
const labels = JSON.parse(readFileSync(path.join(out, "labels.json"), "utf8"));
const kept = [...existing.filter((v) => v !== version), version].sort((a, b) => vnum(a) - vnum(b)).slice(-keep);
for (const v of existing) if (!kept.includes(v)) rmSync(path.join(MODELS, v), { recursive: true, force: true });

const latest = {
  version,
  date: new Date().toISOString().slice(0, 10),
  contract_version: meta.contract_version ?? 1,
  input_size: meta.input_size ?? 64,
  num_classes: labels.length,
  metrics: { val_top1: meta.val_top1 ?? null, val_top5: meta.val_top5 ?? null, val_set: meta.val_set ?? null },
  files,
  versions: kept,
};
writeFileSync(latestPath, JSON.stringify(latest, null, 2) + "\n");
console.log(`published ${version} (${labels.length} classes, ${(files.model.bytes / 1e6).toFixed(1)} MB); kept ${kept.join(", ")}`);

if (deploy) {
  console.log("deploying: railway up -s collect --ci");
  execFileSync("railway", ["up", "-s", "collect", "--ci"], { cwd: APP, stdio: "inherit" });
}
