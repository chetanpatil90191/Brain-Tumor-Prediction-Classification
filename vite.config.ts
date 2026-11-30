import { createReadStream, existsSync, statSync } from 'node:fs'
import { basename, dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { defineConfig, type Plugin } from 'vite'
import react from '@vitejs/plugin-react'

const root = dirname(fileURLToPath(import.meta.url))

/**
 * onnxruntime-web loads its wasm loader with a dynamic `import()`, which the
 * browser turns into `/ort/....mjs?import`. Vite refuses to serve files from
 * /public as modules and answers 500, so dev needs these served as static
 * assets ahead of the transform middleware. Production is unaffected: public/
 * is copied verbatim into dist and served as-is.
 */
function serveOrtRuntime(): Plugin {
  const dir = resolve(root, 'public/ort')
  return {
    name: 'serve-ort-runtime',
    apply: 'serve',
    configureServer(server) {
      server.middlewares.use((req, res, next) => {
        const pathname = (req.url ?? '').split('?')[0]
        if (!pathname.startsWith('/ort/')) return next()

        const file = join(dir, basename(pathname))
        if (!existsSync(file) || !statSync(file).isFile()) return next()

        res.setHeader(
          'Content-Type',
          file.endsWith('.wasm') ? 'application/wasm' : 'text/javascript',
        )
        res.setHeader('Cache-Control', 'no-cache')
        createReadStream(file).pipe(res)
      })
    },
  }
}

export default defineConfig({
  plugins: [react(), serveOrtRuntime()],
})
