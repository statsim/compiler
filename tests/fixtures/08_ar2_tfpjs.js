import tf from '@tensorflow/tfjs'
import tfp from 'tfpjs'
const tfd = tfp.distributions
const tfm = tfp.mcmc

// --- data ---
const y_obs = tf.tensor1d([1, 2.96, 7.05, 15.1, 31.5, 64.1, 129])
const T = 7

// --- model ---
const targetLogProb = ({ alpha, phi1, phi2, sigma }) => {
  return tf.tidy(() => {
    const lp_alpha = new tfd.Normal({ loc: 0, scale: 10 }).logProb(alpha)
    const lp_phi1 = new tfd.Normal({ loc: 0, scale: 1 }).logProb(phi1)
    const lp_phi2 = new tfd.Normal({ loc: 0, scale: 1 }).logProb(phi2)
    const lp_sigma = new tfd.Normal({ loc: 0, scale: 5 }).logProb(sigma)  // HalfN via constraint

    // Likelihood for t=3..T (indices 2..6)
    const y_data = y_obs.dataSync()
    let lp_y = tf.scalar(0)
    for (let t = 2; t < T; t++) {
      const mu_t = tf.add(alpha, tf.add(tf.mul(phi1, y_data[t - 1]), tf.mul(phi2, y_data[t - 2])))
      lp_y = tf.add(lp_y, new tfd.Normal({ loc: mu_t, scale: sigma }).logProb(y_data[t]))
    }

    return tf.addN([lp_alpha, lp_phi1, lp_phi2, lp_sigma, lp_y])
  })
}

// --- inference ---
const kernel = new tfm.DualAveragingStepSizeAdaptation({
  innerKernel: new tfm.TransformedTransitionKernel({
    innerKernel: new tfm.NoUTurnSampler({
      targetLogProbFn: (state) => targetLogProb({ alpha: state[0], phi1: state[1], phi2: state[2], sigma: state[3] }),
      stepSize: 0.1
    }),
    bijectors: [
      new tfp.bijectors.Identity(),
      new tfp.bijectors.Identity(),
      new tfp.bijectors.Identity(),
      new tfp.bijectors.Softplus()   // sigma > 0
    ]
  }),
  numAdaptationSteps: 500
})

const { samples } = await tfm.sampleChain({
  numResults: 2000,
  numBurninSteps: 500,
  currentState: [tf.scalar(0), tf.scalar(0.5), tf.scalar(0.5), tf.scalar(1)],
  kernel
})

console.log('alpha mean:', tf.mean(samples[0]).dataSync()[0])
console.log('phi1 mean:', tf.mean(samples[1]).dataSync()[0])
console.log('phi2 mean:', tf.mean(samples[2]).dataSync()[0])
console.log('sigma mean:', tf.mean(samples[3]).dataSync()[0])
