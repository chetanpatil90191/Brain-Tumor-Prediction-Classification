/**
 * Smoke-tests the running dev server (default http://localhost:5173).
 * Confirms the model, wasm runtime and classifier all work in dev mode, which
 * the dist-based e2e does not cover.
 *
 *   node scripts/smoke.mjs [url]
 */
import { chromium } from 'playwright'
import { readFile } from 'node:fs/promises'
import { fileURLToPath } from 'node:url'
import { join } from 'node:path'

const root = join(fileURLToPath(new URL('.', import.meta.url)), '..')
const URL_UNDER_TEST = process.argv[2] ?? 'http://localhost:5173/'

let failures = 0
const check = (name, ok, detail = '') => {
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${name}${detail ? `  ${detail}` : ''}`)
  if (!ok) failures += 1
}

const browser = await chromium.launch()
const page = await browser.newPage()
const consoleErrors = []
page.on('pageerror', (e) => consoleErrors.push(e.message))
page.on('console', (m) => {
  if (m.type() === 'error') consoleErrors.push(m.text())
})

await page.goto(URL_UNDER_TEST, { waitUntil: 'networkidle' })
check('page loads', (await page.title()).includes('Neuro-Oncology'), await page.title())

// Upload a real glioma image and wait for the classifier.
const image = join(root, '512Glioma-20260925T142145Z-1-001', '512Glioma', 'glioma (1).jpg')
const result = await page.evaluate(async ({ b64 }) => {
  const blob = await (await fetch(`data:image/jpeg;base64,${b64}`)).blob()
  const file = new File([blob], 'glioma (1).jpg', { type: 'image/jpeg' })
  const dt = new DataTransfer()
  dt.items.add(file)
  const input = document.querySelector('input[type=file]')
  if (!input) return { error: 'no file input' }
  input.files = dt.files
  input.dispatchEvent(new Event('change', { bubbles: true }))

  const deadline = Date.now() + 90000
  while (Date.now() < deadline) {
    await new Promise((r) => setTimeout(r, 300))
    const banner = [...document.querySelectorAll('p')].find((p) =>
      p.textContent.startsWith('Classified as'),
    )
    const err = [...document.querySelectorAll('p')].find((p) =>
      p.textContent.startsWith('Classifier unavailable'),
    )
    if (err) return { error: err.textContent }
    if (banner) return { banner: banner.textContent }
  }
  return { error: 'timed out' }
}, { b64: (await readFile(image)).toString('base64') })

check('dev-mode inference returns a real class', !result.error, result.banner ?? result.error)
check('correct class for glioma (1).jpg', (result.banner ?? '').includes('Glioma'), result.banner ?? '')

await page.screenshot({ path: join(root, 'dev-smoke-step1.png'), fullPage: true })

const ignorable = /favicon|Download the React DevTools/i
const realErrors = consoleErrors.filter((e) => !ignorable.test(e))
check('no console errors', realErrors.length === 0, realErrors.slice(0, 3).join(' | '))

await browser.close()
console.log(`\n${failures === 0 ? 'DEV SMOKE PASSED' : `${failures} CHECK(S) FAILED`}`)
process.exit(failures === 0 ? 0 : 1)
