import tf from '@tensorflow/tfjs'
import tfp from 'tfpjs'
const tfd = tfp.distributions
const tfm = tfp.mcmc

// --- data ---
const y_obs = tf.tensor1d([-2.1, -1.8, 0.1, 0.3, 3.0, 3.5])
const N = 6
const K = 3

// --- model ---
const targetLogProb = ({ w_raw, mu, sigma }) => {
  return tf.tidy(() => {
    const w = tf.softmax(w_raw)  // unconstrained → simplex
    const lp_w = new tfd.Dirichlet({ concentration: tf.ones([K]) }).logProb(w)
    const lp_mu = tf.sum(new tfd.Normal({ loc: 0, scale: 10 }).logProb(mu))
    const lp_sigma = tf.sum(new tfd.Normal({ loc: 0, scale: 5 }).logProb(sigma))  // HalfN via constraint

    // Mixture log-likelihood per data point
    const lp_y = tf.sum(
      new tfd.MixtureSameFamily({
        mixtureDist: new tfd.Categorical({ probs: w }),
        componentDist: new tfd.Normal({ loc: mu, scale: sigma })
      }).logProb(y_obs)
    )

    return tf.addN([lp_w, lp_mu, lp_sigma, lp_y])
  })
}

// --- inference ---
const kernel = new tfm.DualAveragingStepSizeAdaptation({
  innerKernel: new tfm.TransformedTransitionKernel({
    innerKernel: new tfm.NoUTurnSampler({
      targetLogProbFn: (state) => targetLogProb({ w_raw: state[0], mu: state[1], sigma: state[2] }),
      stepSize: 0.1
    }),
    bijectors: [
      new tfp.bijectors.Identity(),     // w_raw (unconstrained)
      new tfp.bijectors.Identity(),     // mu
      new tfp.bijectors.Softplus()      // sigma > 0
    ]
  }),
  numAdaptationSteps: 500
})

const { samples } = await tfm.sampleChain({
  numResults: 5000,
  numBurninSteps: 1000,
  currentState: [tf.zeros([K]), tf.tensor1d([-2, 0, 3]), tf.ones([K])],
  kernel
})

console.log('mu means:', tf.mean(samples[1], 0).dataSync())
console.log('sigma means:', tf.mean(samples[2], 0).dataSync())
