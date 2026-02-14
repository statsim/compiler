import tf from '@tensorflow/tfjs'
import tfp from 'tfpjs'
const tfd = tfp.distributions
const tfm = tfp.mcmc

// --- data ---
const n_A = 1000
const n_B = 1100
const conversions_A = 100
const conversions_B = 130

// --- model ---
const targetLogProb = ({ p_A, p_B }) => {
  return tf.tidy(() => {
    const lp_pA = new tfd.Beta({ concentration1: 1, concentration0: 1 }).logProb(p_A)
    const lp_pB = new tfd.Beta({ concentration1: 1, concentration0: 1 }).logProb(p_B)
    const lp_obsA = new tfd.Binomial({ totalCount: n_A, probs: p_A }).logProb(conversions_A)
    const lp_obsB = new tfd.Binomial({ totalCount: n_B, probs: p_B }).logProb(conversions_B)
    return tf.addN([lp_pA, lp_pB, lp_obsA, lp_obsB])
  })
}

// --- inference ---
const kernel = new tfm.DualAveragingStepSizeAdaptation({
  innerKernel: new tfm.TransformedTransitionKernel({
    innerKernel: new tfm.NoUTurnSampler({
      targetLogProbFn: (state) => targetLogProb({ p_A: state[0], p_B: state[1] }),
      stepSize: 0.1
    }),
    bijectors: [new tfp.bijectors.Sigmoid(), new tfp.bijectors.Sigmoid()]
  }),
  numAdaptationSteps: 500
})

const { samples } = await tfm.sampleChain({
  numResults: 10000,
  numBurninSteps: 1000,
  currentState: [tf.scalar(0.5), tf.scalar(0.5)],
  kernel
})

// --- derived quantities ---
const p_A_samples = samples[0]
const p_B_samples = samples[1]
const diff = tf.sub(p_B_samples, p_A_samples)
console.log('diff mean:', tf.mean(diff).dataSync()[0])
console.log('P(B > A):', tf.mean(tf.cast(tf.greater(diff, 0), 'float32')).dataSync()[0])
