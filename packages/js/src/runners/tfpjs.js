/**
 * TFP.js runner — executes compiled module code in the host environment.
 *
 * Supports three modes:
 *   runner.run(data, options)   — run inference, return results
 *   runner.build(data)          — return model object for custom inference
 *   runner.code                 — raw code string
 *   runner.exports              — lazy build() with no data
 *
 * Host functions are passed alongside data — they're auto-separated:
 *   runner.run({ images, labels, encode: myEncoder })
 */
export class TfpjsRunner {
  /**
   * @param {{ code: string, dataNames: string[], paramNames: string[], inferenceMode: string }} result
   */
  constructor (result) {
    this.code = result.code
    this.dataNames = result.dataNames
    this.paramNames = result.paramNames
    this.inferenceMode = result.inferenceMode
    this._module = null
    this._exports = null
  }

  /**
   * Lazily load the generated module code.
   * @returns {Promise<object>} the evaluated module exports
   */
  async _loadModule () {
    if (this._module) return this._module
    const blob = new Blob([this.code], { type: 'text/javascript' })
    const url = URL.createObjectURL(blob)
    try {
      this._module = await import(url)
    } finally {
      URL.revokeObjectURL(url)
    }
    return this._module
  }

  /**
   * Separate data from host functions in a merged input object.
   * Functions are extracted into ext, everything else stays as data.
   */
  _separate (input) {
    const data = {}
    const ext = {}
    for (const [k, v] of Object.entries(input || {})) {
      if (typeof v === 'function') {
        ext[k] = v
      } else {
        data[k] = v
      }
    }
    return { data, ext }
  }

  /**
   * Run inference.
   * @param {object} [input={}] - data + host functions (auto-separated)
   * @param {object} [options={}] - inference options (numResults, numBurninSteps, etc.)
   * @returns {Promise<object>} inference results keyed by parameter name
   */
  async run (input = {}, options = {}) {
    const mod = await this._loadModule()
    const { data, ext } = this._separate(input)
    if (this.inferenceMode === 'optimize') {
      return mod.runOptimization(data, ext, options)
    }
    return mod.runInference(data, ext, options)
  }

  /**
   * Build model without running inference.
   * Returns the model object for custom extension.
   * @param {object} [input={}] - data + host functions (auto-separated)
   * @returns {Promise<object>} model object with targetLogProb, bijectors, etc.
   */
  async build (input = {}) {
    const mod = await this._loadModule()
    const { data, ext } = this._separate(input)
    if (this.inferenceMode === 'optimize') {
      return mod.createOptimizer(data, ext)
    }
    return mod.createModel(data, ext)
  }

  /**
   * Lazy exports — calls build() with empty data.
   * @returns {Promise<object>} model object
   */
  get exports () {
    if (!this._exports) {
      this._exports = this.build()
    }
    return this._exports
  }
}
