import { existsSync, statSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

const root = join(dirname(fileURLToPath(import.meta.url)), '..')
const dist = join(root, 'dist')

const required = [
  { path: join(dist, 'models', 'brain-tumor-cnn.onnx'), label: 'ONNX model' },
  { path: join(dist, 'models', 'labels.json'), label: 'labels.json' },
  { path: join(dist, 'models', 'metrics.json'), label: 'metrics.json' },
  { path: join(dist, 'ort', 'ort-wasm-simd-threaded.wasm'), label: 'onnxruntime wasm' },
  { path: join(dist, 'ort', 'ort-wasm-simd-threaded.mjs'), label: 'onnxruntime loader' },
]

let failed = false

for (const { path, label } of required) {
  if (!existsSync(path)) {
    console.error(`MISSING: ${label} (${path})`)
    failed = true
    continue
  }
  console.log(`ok  ${label}  ${(statSync(path).size / 1024).toFixed(0)} KB`)
}

if (failed) {
  console.error('\nbuild output incomplete - the app cannot run inference in the browser.')
  process.exit(1)
}
