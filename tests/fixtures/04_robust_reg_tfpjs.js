import tf from '@tensorflow/tfjs'
import tfp from 'tfpjs'
const tfd = tfp.distributions
const tfm = tfp.mcmc

// --- data ---
const x = tf.tensor1d([1, 2, 3, 4, 5])
const y_obs = tf.tensor1d([2.1, 4.0, 6.2, 7.8, 100])  // outlier at index 4
const N = 5

// --- model ---
const targetLogProb = ({ a, b, sigma, nu }) => {
  return tf.tidy(() => {
    const lp_a = new tfd.Normal({ loc: 0, scale: 10 }).logProb(a)
    const lp_b = new tfd.Normal({ loc: 0, scale: 10 }).logProb(b)
    const lp_sigma = new tfd.Normal({ loc: 0, scale: 5 }).logProb(sigma)   // HalfN via constraint
    const lp_nu = new tfd.Exponential({ rate: 1 / 30 }).logProb(nu)
    const mu = tf.add(a, tf.mul(b, x))
    const lp_y = tf.sum(new tfd.StudentT({ df: nu, loc: mu, scale: sigma }).logProb(y_obs))
    return tf.addN([lp_a, lp_b, lp_sigma, lp_nu, lp_y])
  })
}

// --- inference ---
const kernel = new tfm.DualAveragingStepSizeAdaptation({
  innerKernel: new tfm.TransformedTransitionKernel({
    innerKernel: new tfm.NoUTurnSampler({
      targetLogProbFn: (state) => targetLogProb({ a: state[0], b: state[1], sigma: state[2], nu: state[3] }),
      stepSize: 0.1
    }),
    bijectors: [
      new tfp.bijectors.Identity(),
      new tfp.bijectors.Identity(),
      new tfp.bijectors.Softplus(),   // sigma > 0
      new tfp.bijectors.Softplus()    // nu > 0
    ]
  }),
  numAdaptationSteps: 500
})

const { samples } = await tfm.sampleChain({
  numResults: 2000,
  numBurninSteps: 500,
  currentState: [tf.scalar(0), tf.scalar(1), tf.scalar(1), tf.scalar(10)],
  kernel
})

console.log('a mean:', tf.mean(samples[0]).dataSync()[0])
console.log('b mean:', tf.mean(samples[1]).dataSync()[0])
console.log('sigma mean:', tf.mean(samples[2]).dataSync()[0])
console.log('nu mean:', tf.mean(samples[3]).dataSync()[0])
