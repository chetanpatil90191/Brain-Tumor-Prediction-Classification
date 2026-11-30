/**
 * Verifies src/lib/gnn.ts (TypeScript, browser) against an independent numpy reference
 * of the same inductive GraphSAGE procedure.
 *
 *   python training/gnn_reference.py     # writes training/gnn_reference.json
 *   node scripts/gnn-check.mjs
 */
import { readFileSync } from 'node:fs'
import { join, dirname } from 'node:path'
import { fileURLToPath } from 'node:url'
import ts from 'typescript'

const root = join(dirname(fileURLToPath(import.meta.url)), '..')
const src = readFileSync(join(root, 'src/lib/gnn.ts'), 'utf8')
const js = ts.transpileModule(src, { compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2020 } })
  .outputText.replace(/import\.meta\.env\.BASE_URL/g, '"/"')
const mod = await import('data:text/javascript;base64,' + Buffer.from(js).toString('base64'))

const model = JSON.parse(readFileSync(join(root, 'public/models/gnn.json'), 'utf8'))
const ref = JSON.parse(readFileSync(join(root, 'training/gnn_reference.json'), 'utf8'))

// Tolerance 2e-3: near-duplicate dataset images tie on similarity, so the two
// implementations may pick different (equivalent) neighbours; labels must match exactly.
let worst = 0, labelMismatch = 0
for (const r of ref.cases) {
  const sub = { ...model, nodes: model.nodes.filter((_, i) => i !== r.index) }
  const out = mod.runGnn(sub, model.nodes[r.index].x)
  const d = Math.max(...out.probabilities.map((p, i) => Math.abs(p.probability - r.probs[i])))
  worst = Math.max(worst, d)
  if (out.label !== model.classes[r.pred]) labelMismatch += 1
}
console.log(`${ref.cases.length} nodes compared; max probability difference ${worst.toExponential(2)}; label mismatches ${labelMismatch}`)
if (labelMismatch || worst > 2e-3) { console.error('GNN PARITY FAILED'); process.exit(1) }
console.log('GNN PARITY PASSED')
