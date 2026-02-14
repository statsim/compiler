import tf from '@tensorflow/tfjs'
import tfp from 'tfpjs'
const tfd = tfp.distributions
const tfm = tfp.mcmc

// --- data ---
const x_obs = 7

// --- model ---
const targetLogProb = ({ p }) => {
  return tf.tidy(() => {
    const lp_p = new tfd.Beta({ concentration1: 1, concentration0: 1 }).logProb(p)
    const lp_x = new tfd.Binomial({ totalCount: 10, probs: p }).logProb(x_obs)
    return tf.addN([lp_p, lp_x])
  })
}

// --- inference ---
const kernel = new tfm.DualAveragingStepSizeAdaptation({
  innerKernel: new tfm.TransformedTransitionKernel({
    innerKernel: new tfm.NoUTurnSampler({
      targetLogProbFn: (state) => targetLogProb({ p: state[0] }),
      stepSize: 0.1
    }),
    bijectors: [new tfp.bijectors.Sigmoid()]
  }),
  numAdaptationSteps: 500
})

const { samples } = await tfm.sampleChain({
  numResults: 5000,
  numBurninSteps: 500,
  currentState: [tf.scalar(0.5)],
  kernel
})

const p_samples = samples[0]
console.log('p mean:', tf.mean(p_samples).dataSync()[0])
