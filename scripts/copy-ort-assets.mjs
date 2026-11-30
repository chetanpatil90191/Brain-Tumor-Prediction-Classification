import { copyFileSync, mkdirSync, existsSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

const root = join(dirname(fileURLToPath(import.meta.url)), '..')
const source = join(root, 'node_modules', 'onnxruntime-web', 'dist')
const target = join(root, 'public', 'ort')

const files = ['ort-wasm-simd-threaded.mjs', 'ort-wasm-simd-threaded.wasm']

mkdirSync(target, { recursive: true })

for (const file of files) {
  const from = join(source, file)
  if (!existsSync(from)) {
    console.error(`missing ${from} - reinstall onnxruntime-web`)
    process.exit(1)
  }
  copyFileSync(from, join(target, file))
  console.log(`copied ${file}`)
}
