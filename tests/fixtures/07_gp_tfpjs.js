import tf from '@tensorflow/tfjs'
import tfp from 'tfpjs'
const tfd = tfp.distributions
const tfm = tfp.mcmc

// --- data ---
const x = tf.tensor1d([0, 1, 2, 3, 4])
const y_obs = tf.tensor1d([0.5, 0.2, -0.3, 0.1, 0.8])
const N = 5

// --- helpers ---
function sqExpKernel (x, amp, ls) {
  const x1 = tf.expandDims(x, 1)  // [N, 1]
  const x2 = tf.expandDims(x, 0)  // [1, N]
  const sqdist = tf.square(tf.sub(x1, x2))
  return tf.mul(tf.square(amp), tf.exp(tf.mul(-0.5, tf.div(sqdist, tf.square(ls)))))
}

// --- model ---
const targetLogProb = ({ ls, amp, sigma }) => {
  return tf.tidy(() => {
    const lp_ls = new tfd.LogNormal({ loc: 0, scale: 1 }).logProb(ls)
    const lp_amp = new tfd.Normal({ loc: 0, scale: 2 }).logProb(amp)     // HalfN via constraint
    const lp_sigma = new tfd.Normal({ loc: 0, scale: 1 }).logProb(sigma) // HalfN via constraint

    const K = tf.add(sqExpKernel(x, amp, ls), tf.mul(tf.square(sigma), tf.eye(N)))
    const lp_y = new tfd.MultivariateNormalDiag({ loc: tf.zeros([N]), scaleDiag: tf.sqrt(tf.diag(K)) }).logProb(y_obs)
    // Note: full MvN with Cholesky would be more accurate; diag is an approximation for fixture

    return tf.addN([lp_ls, lp_amp, lp_sigma, lp_y])
  })
}

// --- inference ---
const kernel = new tfm.DualAveragingStepSizeAdaptation({
  innerKernel: new tfm.TransformedTransitionKernel({
    innerKernel: new tfm.NoUTurnSampler({
      targetLogProbFn: (state) => targetLogProb({ ls: state[0], amp: state[1], sigma: state[2] }),
      stepSize: 0.1
    }),
    bijectors: [
      new tfp.bijectors.Softplus(),   // ls > 0
      new tfp.bijectors.Softplus(),   // amp > 0
      new tfp.bijectors.Softplus()    // sigma > 0
    ]
  }),
  numAdaptationSteps: 500
})

const { samples } = await tfm.sampleChain({
  numResults: 1000,
  numBurninSteps: 500,
  currentState: [tf.scalar(1), tf.scalar(1), tf.scalar(0.5)],
  kernel
})

console.log('ls mean:', tf.mean(samples[0]).dataSync()[0])
console.log('amp mean:', tf.mean(samples[1]).dataSync()[0])
console.log('sigma mean:', tf.mean(samples[2]).dataSync()[0])
