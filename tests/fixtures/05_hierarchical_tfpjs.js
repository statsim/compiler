import tf from '@tensorflow/tfjs'
import tfp from 'tfpjs'
const tfd = tfp.distributions
const tfm = tfp.mcmc

// --- data ---
const J = 8
const y_obs = tf.tensor1d([28, 8, -3, 7, -1, 1, 18, 12])
const sigma_y = tf.tensor1d([15, 10, 16, 11, 9, 11, 10, 18])

// --- model ---
const targetLogProb = ({ mu, tau, theta }) => {
  return tf.tidy(() => {
    const lp_mu = new tfd.Normal({ loc: 0, scale: 10 }).logProb(mu)
    // HalfCauchy(5) via Cauchy(0,5) + constraint
    const lp_tau = tf.sub(
      new tfd.StudentT({ df: 1, loc: 0, scale: 5 }).logProb(tau),
      tf.log(2)  // adjust for half distribution
    )
    const lp_theta = tf.sum(new tfd.Normal({ loc: mu, scale: tau }).logProb(theta))
    const lp_y = tf.sum(new tfd.Normal({ loc: theta, scale: sigma_y }).logProb(y_obs))
    return tf.addN([lp_mu, lp_tau, lp_theta, lp_y])
  })
}

// --- inference ---
const kernel = new tfm.DualAveragingStepSizeAdaptation({
  innerKernel: new tfm.TransformedTransitionKernel({
    innerKernel: new tfm.NoUTurnSampler({
      targetLogProbFn: (state) => targetLogProb({ mu: state[0], tau: state[1], theta: state[2] }),
      stepSize: 0.1
    }),
    bijectors: [
      new tfp.bijectors.Identity(),     // mu
      new tfp.bijectors.Softplus(),      // tau > 0
      new tfp.bijectors.Identity()       // theta (vector)
    ]
  }),
  numAdaptationSteps: 500
})

const { samples } = await tfm.sampleChain({
  numResults: 5000,
  numBurninSteps: 1000,
  currentState: [tf.scalar(0), tf.scalar(5), tf.zeros([J])],
  kernel
})

console.log('mu mean:', tf.mean(samples[0]).dataSync()[0])
console.log('tau mean:', tf.mean(samples[1]).dataSync()[0])
console.log('theta means:', tf.mean(samples[2], 0).dataSync())
