import tf from '@tensorflow/tfjs'
import tfp from 'tfpjs'
const tfd = tfp.distributions
const tfm = tfp.mcmc

// --- data ---
const y_obs = [4, 5, 3, 6, 4, 5, 12, 14, 11, 13]  // changepoint around t=6
const T = 10

// --- model ---
// Note: discrete changepoint τ is marginalized out analytically
// For each candidate τ, compute log P(data|τ, rate_1, rate_2) and log_sum_exp over τ
const targetLogProb = ({ rate_1, rate_2 }) => {
  return tf.tidy(() => {
    const lp_rate1 = new tfd.Exponential({ rate: 1 }).logProb(rate_1)
    const lp_rate2 = new tfd.Exponential({ rate: 1 }).logProb(rate_2)

    // Marginalize over discrete τ (uniform prior over 1..T)
    const logPriorTau = -Math.log(T)
    const logLiks = []
    for (let tau = 1; tau <= T; tau++) {
      let ll = logPriorTau
      for (let t = 0; t < T; t++) {
        const rate = t < tau - 1 ? rate_1 : rate_2
        ll = tf.add(ll, new tfd.Poisson({ rate }).logProb(y_obs[t]))
      }
      logLiks.push(ll)
    }
    const lp_y = tf.logSumExp(tf.stack(logLiks))

    return tf.addN([lp_rate1, lp_rate2, lp_y])
  })
}

// --- inference ---
const kernel = new tfm.DualAveragingStepSizeAdaptation({
  innerKernel: new tfm.TransformedTransitionKernel({
    innerKernel: new tfm.NoUTurnSampler({
      targetLogProbFn: (state) => targetLogProb({ rate_1: state[0], rate_2: state[1] }),
      stepSize: 0.1
    }),
    bijectors: [
      new tfp.bijectors.Softplus(),   // rate_1 > 0
      new tfp.bijectors.Softplus()    // rate_2 > 0
    ]
  }),
  numAdaptationSteps: 500
})

const { samples } = await tfm.sampleChain({
  numResults: 5000,
  numBurninSteps: 1000,
  currentState: [tf.scalar(5), tf.scalar(10)],
  kernel
})

console.log('rate_1 mean:', tf.mean(samples[0]).dataSync()[0])
console.log('rate_2 mean:', tf.mean(samples[1]).dataSync()[0])
