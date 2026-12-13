import { readFileSync, writeFileSync, existsSync } from 'node:fs';
import { dirname, relative, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { spawnSync } from 'node:child_process';

// Render the reviewed specifications. Updating architecture facts is a separate
// source-review step; this script never infers topology or changes evidence pins.
const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const readJson = (path) => JSON.parse(readFileSync(path, 'utf8'));
const portable = (path) => relative(root, path).replaceAll('\\', '/');
const cli = process.argv[2]
  ? resolve(process.argv[2])
  : resolve(root, '.tmp/archify/archify/bin/archify.mjs');

if (process.argv.length > 3 || !existsSync(cli)) {
  console.error('Usage: node scripts/generate-architecture.mjs [path/to/archify/bin/archify.mjs]');
  console.error('Download Archify v3.0.1 as described in docs/architecture/README.md.');
  process.exit(1);
}
const version = readJson(resolve(dirname(cli), '../package.json')).version;
if (version !== '3.0.1') {
  console.error(`Expected Archify 3.0.1; found ${version}. Use the pinned version for these artifacts.`);
  process.exit(1);
}

const diagrams = readJson(resolve(root, 'docs/architecture/diagrams.json'));
const runId = `${new Date().toISOString().replaceAll(/[-:.]/g, '')}-${process.pid}`;
const validation = { archifyVersion: version, generatedAt: new Date().toISOString(), diagrams: [] };
let failed = false;

for (const diagram of diagrams) {
  const candidatePath = resolve(root, diagram.candidate);
  const candidate = readJson(candidatePath);
  const evidenceDir = resolve(dirname(candidatePath), 'checks', runId);
  const args = [cli, 'finalize', candidate.diagram_type, candidatePath,
    resolve(root, candidate.meta.output), '--repo-root', root,
    '--quality', 'showcase', '--out-dir', evidenceDir, '--json'];
  const result = spawnSync(process.execPath, args, {
    cwd: root, encoding: 'utf8', windowsHide: true, timeout: 120000,
    maxBuffer: 8 * 1024 * 1024,
  });
  let receipt;
  try {
    receipt = JSON.parse(result.stdout.trim());
  } catch {
    // Keep the failure visible even if the tool could not publish a receipt.
    receipt = { ok: false, diagnostics: [{ message: result.error?.message || result.stderr || result.stdout || 'Archify returned no receipt.' }] };
  }
  const ok = result.status === 0 && receipt.ok === true;
  const entry = {
    name: diagram.name, type: candidate.diagram_type, ok,
    candidate: diagram.candidate, output: candidate.meta.output,
    specificationSha256: receipt.specification?.sha256 ?? null,
    artifactSha256: receipt.artifact?.sha256 ?? null,
    gates: receipt.gates ?? {},
    diagnostics: receipt.diagnostics ?? [],
    receipt: receipt.evidence?.receipt ? portable(receipt.evidence.receipt) : null,
    browserReceipt: receipt.evidence?.browserCheckReceipt ? portable(receipt.evidence.browserCheckReceipt) : null,
    visualReview: 'not-requested',
  };
  validation.diagrams.push(entry);
  writeFileSync(resolve(root, 'docs/architecture/validation.json'), JSON.stringify(validation, null, 2) + '\n');
  console.log(`${diagram.name}: ${ok ? 'PASS' : 'FAIL'} - ${candidate.meta.output}`);
  if (receipt.update?.noticeRequired) console.log(receipt.update.noticeText);
  if (!ok) {
    console.error(JSON.stringify(entry.diagnostics, null, 2));
    failed = true;
    break;
  }
}
process.exitCode = failed ? 1 : 0;
