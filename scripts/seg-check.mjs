/**
 * Checks the TypeScript lesion mask (src/lib/imageProcessing.ts) against the numpy/OpenCV
 * reference on real dataset slices.
 *   python training/seg_reference.py && node scripts/seg-check.mjs
 */
import { readFileSync } from 'node:fs'
import { join, dirname } from 'node:path'
import { fileURLToPath } from 'node:url'
import ts from 'typescript'

const root = join(dirname(fileURLToPath(import.meta.url)), '..')
const src = readFileSync(join(root, 'src/lib/imageProcessing.ts'), 'utf8')
const js = ts.transpileModule(src, { compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2020 } }).outputText
const mod = await import('data:text/javascript;base64,' + Buffer.from(js).toString('base64'))
const cases = JSON.parse(readFileSync(join(root, 'training/seg_reference.json'), 'utf8'))

let worst = 1
for (const c of cases) {
  const r = mod.segmentLesion(Uint8ClampedArray.from(c.gray), 224, 224)
  let inter = 0, union = 0
  for (let i = 0; i < r.mask.length; i += 1) {
    const a = r.mask[i] === 1, b = c.mask[i] === '1'
    if (a && b) inter += 1
    if (a || b) union += 1
  }
  const iou = union === 0 ? 1 : inter / union
  worst = Math.min(worst, iou)
  console.log(`${iou >= 0.9 ? 'ok  ' : 'FAIL'} ${c.file.padEnd(24)} IoU ${iou.toFixed(3)}  inner threshold ${r.threshold} (ref ${c.inner})`)
}
if (worst < 0.9) { console.error('SEGMENTATION PARITY FAILED'); process.exit(1) }
console.log('SEGMENTATION PARITY PASSED')
