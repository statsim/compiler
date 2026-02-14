// WASM loader — loads the statsim compiler WASM module
let wasmModule = null

export async function loadWasm () {
  if (wasmModule) return wasmModule

  // Dynamic import of the emscripten-generated glue code
  const { default: createStatsim } = await import('../wasm/statsim.js')
  wasmModule = await createStatsim()
  return wasmModule
}

export function getWasm () {
  if (!wasmModule) throw new Error('WASM not loaded — call loadWasm() first')
  return wasmModule
}
