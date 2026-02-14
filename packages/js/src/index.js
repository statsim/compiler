import { loadWasm, getWasm } from './wasm.js'
import { TfpjsRunner } from './runners/tfpjs.js'

// Ensure WASM is loaded before any operations
let initialized = false

async function ensureInit () {
  if (!initialized) {
    await loadWasm()
    initialized = true
  }
}

/**
 * Parse .sm source into an opaque block handle.
 * @param {string} source - StatSim model source
 * @returns {Promise<number>} block handle
 */
export async function parse (source) {
  await ensureInit()
  const wasm = getWasm()
  const h1 = wasm.parse(source)
  const h2 = wasm.expand(h1)
  wasm.free(h1)
  return h2
}

/**
 * Compile blocks to target code (script mode).
 * @param {number} handle - block handle from parse()
 * @param {object} opts - { target: 'tfpjs'|'pymc'|'stan'|'z3' }
 * @returns {string} generated code
 */
export function compileScript (handle, opts) {
  const wasm = getWasm()
  return wasm.compileScript(handle, opts.target)
}

/**
 * Compile blocks to target code (module mode) with metadata.
 * @param {number} handle - block handle from parse()
 * @param {object} opts - { target: 'tfpjs'|'pymc'|'stan'|'z3' }
 * @returns {{ code: string, dataNames: string[], paramNames: string[], inferenceMode: string }}
 */
export function compile (handle, opts) {
  const wasm = getWasm()
  return wasm.compileModule(handle, opts.target)
}

/**
 * Free a block handle when no longer needed.
 * @param {number} handle
 */
export function free (handle) {
  const wasm = getWasm()
  wasm.free(handle)
}

/**
 * High-level API: parse + compile + return a runner.
 * @param {string} source - StatSim model source
 * @param {object} opts - { target: 'tfpjs'|'pymc'|'stan'|'z3' }
 * @returns {Promise<TfpjsRunner>} runner with .run(), .build(), .code
 */
export async function model (source, opts = { target: 'tfpjs' }) {
  const handle = await parse(source)
  const result = compile(handle, opts)
  free(handle)

  if (opts.target === 'tfpjs') {
    return new TfpjsRunner(result)
  }

  // Generic runner for other targets — code + metadata only
  return {
    code: result.code,
    dataNames: result.dataNames,
    paramNames: result.paramNames,
    inferenceMode: result.inferenceMode
  }
}

export { loadWasm }
