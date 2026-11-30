/**
 * Browser end-to-end check. Runs the real ONNX classifier inside Chromium against
 * labelled images from the dataset, so the browser path is verified against the
 * same ground truth training/train.py measured.
 *
 *   node scripts/e2e.mjs
 */
import { chromium } from 'playwright'
import { createServer } from 'node:http'
import { readFile, readdir, writeFile } from 'node:fs/promises'
import { existsSync } from 'node:fs'
import { extname, join, normalize } from 'node:path'
import { fileURLToPath } from 'node:url'

const root = join(fileURLToPath(new URL('.', import.meta.url)), '..')
const dist = join(root, 'dist')
const PORT = 4183

const MIME = {
  '.html': 'text/html',
  '.js': 'text/javascript',
  '.mjs': 'text/javascript',
  '.css': 'text/css',
  '.json': 'application/json',
  '.wasm': 'application/wasm',
  '.onnx': 'application/octet-stream',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.csv': 'text/csv',
}

const server = createServer(async (req, res) => {
  const url = decodeURIComponent((req.url ?? '/').split('?')[0])
  const relative = normalize(url === '/' ? '/index.html' : url).replace(/^([/\\])+/, '')
  const file = join(dist, relative)

  if (!existsSync(file)) {
    res.writeHead(404).end('not found')
    return
  }
  const body = await readFile(file)
  res.writeHead(200, { 'content-type': MIME[extname(file)] ?? 'application/octet-stream' })
  res.end(body)
})

async function collectJpgs(dir) {
  const found = []
  for (const entry of await readdir(dir, { withFileTypes: true })) {
    const full = join(dir, entry.name)
    if (entry.isDirectory()) found.push(...(await collectJpgs(full)))
    else if (entry.name.toLowerCase().endsWith('.jpg')) found.push(full)
  }
  return found
}

async function pickSamples(perClass) {
  const samples = []
  for (const dir of await readdir(root, { withFileTypes: true })) {
    if (!dir.isDirectory() || !dir.name.startsWith('512')) continue
    const label = ['Glioma', 'Meningioma', 'Normal', 'Pituitary'].find((c) => dir.name.includes(c))
    if (!label) continue
    const files = (await collectJpgs(join(root, dir.name))).sort()
    for (let i = 0; i < Math.min(perClass, files.length); i += 1) {
      samples.push({ path: files[i], label })
    }
  }
  return samples
}

let checkCount = 0
let failures = 0
const check = (name, ok, detail = '') => {
  checkCount += 1
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${name}${detail ? `  ${detail}` : ''}`)
  if (!ok) failures += 1
}

/**
 * Uploads an image through the app's own file input and waits for the real
 * classifier to finish. Returns { label, probability, error }.
 */
async function classifyInPage(page, filePath) {
  return page.evaluate(async ({ b64 }) => {
    const blob = await (await fetch(`data:image/jpeg;base64,${b64}`)).blob()
    const file = new File([blob], 'scan.jpg', { type: 'image/jpeg' })
    const dt = new DataTransfer()
    dt.items.add(file)
    const input = document.querySelector('input[type=file]')
    if (!input) return { error: 'no file input on the current step' }
    input.files = dt.files
    input.dispatchEvent(new Event('change', { bubbles: true }))

    const deadline = Date.now() + 60000
    while (Date.now() < deadline) {
      await new Promise((r) => setTimeout(r, 250))
      const banner = [...document.querySelectorAll('p')].find((p) =>
        p.textContent.startsWith('Classified as'),
      )
      const err = [...document.querySelectorAll('p')].find((p) =>
        p.textContent.startsWith('Classifier unavailable'),
      )
      if (err) return { error: err.textContent }
      if (banner) {
        const m = banner.textContent.match(/Classified as\s+(\w+)\s+at\s+([\d.]+)%/)
        const imgs = [...document.querySelectorAll('img')].map((i) => i.src)
        return {
          label: m?.[1],
          probability: m ? Number(m[2]) : null,
          lastImage: imgs[imgs.length - 1] ?? '',
        }
      }
    }
    return { error: 'timed out waiting for classification' }
  }, { b64: (await readFile(filePath)).toString('base64') })
}

await new Promise((resolve) => server.listen(PORT, resolve))
console.log(`serving dist on :${PORT}\n`)

const browser = await chromium.launch()
const page = await browser.newPage()
page.on('pageerror', (error) => console.log(`  [page error] ${error.message}`))

await page.goto(`http://localhost:${PORT}/`, { waitUntil: 'networkidle' })

// 1. No fabricated meningioma in the DOM before anything is classified.
const initialText = await page.textContent('body')
check(
  'no hardcoded 73.4% before inference',
  !initialText.includes('73.4'),
  initialText.includes('73.4') ? 'found 73.4' : '',
)
check('pipeline bar renders', (await page.textContent('body')).includes('Grad-CAM'))

// 2. Feed real images through the app's own upload path.
const samples = await pickSamples(6)
console.log(`\nclassifying ${samples.length} real dataset images in-browser...\n`)

const browserResults = []
let ranOk = 0
let modelCorrect = 0

for (const sample of samples) {
  const result = await classifyInPage(page, sample.path)
  const name = sample.path.split(/[\\/]/).pop()

  if (result.error) {
    // A failure here is an app bug: the classifier could not run at all.
    check(`inference runs for ${name}`, false, result.error)
    continue
  }

  ranOk += 1
  const correct = result.label === sample.label
  if (correct) modelCorrect += 1

  console.log(
    `     ${correct ? 'right' : 'WRONG'}  ${sample.label.padEnd(11)} ${name.padEnd(22)} ` +
      `-> ${result.label} ${result.probability}%`,
  )
  browserResults.push({ file: sample.path, browser: result.label, browserProb: result.probability })
}

console.log('')
check('inference ran for every image', ranOk === samples.length, `${ranOk}/${samples.length}`)
// Glioma and meningioma are the confusable pair, so the sample sits below the
// 91.9% headline. This asserts the pipeline works, not that the model is perfect.
check('sample accuracy >= 80%', modelCorrect / ranOk >= 0.8, `${((modelCorrect / ranOk) * 100).toFixed(1)}%`)

await writeFile(
  join(root, 'dist', 'e2e-predictions.json'),
  JSON.stringify(browserResults, null, 2),
)
console.log(`\nwrote dist/e2e-predictions.json (${browserResults.length} rows) for the Python cross-check\n`)

// 3. Step 2 shows real metrics from metrics.json.
await page.click('text=EXECUTE END-TO-END ANALYSIS')
await page.waitForTimeout(3000)
const step2 = await page.textContent('body')
check('navigated to step 2', step2.includes('CNN Classification'))
check('real test accuracy shown', /91\.9%/.test(step2), 'looking for 91.9%')
check('confusion matrix rendered', step2.includes('Confusion Matrix'))
check('no fabricated dice/IoU', !step2.includes('Dice Score'))
check('Grad-CAM panel cites true Grad-CAM', step2.includes('global average pooling'))

await page.screenshot({ path: join(root, 'dist', 'e2e-step2.png'), fullPage: true })

// 4. Step 4 uses the real prediction, not a literal.
await page.click('text=AI-Assisted').catch(() => {})
await page.waitForTimeout(1200)
const step4 = await page.textContent('body')
check('step 4 has no fabricated GNN percentages', !step4.includes('70.5%') && !step4.includes('92.4%'))
check('step 4 reports the real GraphSAGE benchmark', /benchmark accuracy \d+\.\d%/.test(step4))
check('step 4 shows CNN/GraphSAGE agreement', /CNN and GraphSAGE (agree|disagree)/.test(step4))

// 5. Grad-CAM is a real per-image map, not a static overlay. Needs Step 1 for the
// file input, so navigate back first.
await page.click('text=Patient Intake').catch(() => {})
await page.waitForTimeout(800)

const camDigests = []
for (const name of ['glioma (1).jpg', 'M_10.jpg', 'normal (1).jpg']) {
  const found = (await collectJpgs(root)).find((p) => p.endsWith(name))
  if (!found) continue
  const result = await classifyInPage(page, found)
  if (result.error) {
    check(`grad-cam for ${name}`, false, result.error)
    continue
  }
  const src = result.lastImage
  let hash = 0
  for (let i = 0; i < src.length; i += 1) hash = (Math.imul(hash, 31) + src.charCodeAt(i)) | 0
  camDigests.push({ name, length: src.length, hash })
}

check(
  'grad-cam overlay is a substantial png',
  camDigests.length === 3 && camDigests.every((d) => d.length > 5000),
  camDigests.map((d) => `${d.length}b`).join(' '),
)
check(
  'grad-cam differs per image',
  camDigests.length === 3 && new Set(camDigests.map((d) => d.hash)).size === 3,
  camDigests.map((d) => d.hash).join(' '),
)

await browser.close()
server.close()

console.log(`\n${failures === 0 ? `ALL ${checkCount} CHECKS PASSED` : `${failures} of ${checkCount} CHECK(S) FAILED`}`)
process.exit(failures === 0 ? 0 : 1)
