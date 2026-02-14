// Portfolio optimization — Z3/optimization target, not MCMC
// TFP.js fixture uses simple gradient-based optimization via tf.js

import tf from '@tensorflow/tfjs'

// --- data ---
const D = 3
const mu = tf.tensor1d([0.12, 0.10, 0.07])  // expected returns
const cov = tf.tensor2d([
  [0.04, 0.006, 0.002],
  [0.006, 0.025, 0.004],
  [0.002, 0.004, 0.01]
])
const min_return = 0.09

// --- optimization ---
const w_raw = tf.variable(tf.zeros([D]))

function loss () {
  return tf.tidy(() => {
    const w = tf.softmax(w_raw)  // enforce simplex constraint
    const portfolio_return = tf.dot(w, mu)
    const risk = tf.dot(w, tf.dot(cov, w))

    // Penalty for return constraint violation
    const return_penalty = tf.mul(100, tf.relu(tf.sub(min_return, portfolio_return)))
    return tf.add(risk, return_penalty)
  })
}

const optimizer = tf.train.adam(0.01)
for (let i = 0; i < 2000; i++) {
  optimizer.minimize(() => loss())
}

const w_opt = tf.softmax(w_raw)
console.log('weights:', w_opt.dataSync())
console.log('return:', tf.dot(w_opt, mu).dataSync()[0])
console.log('risk:', tf.dot(w_opt, tf.dot(cov, w_opt)).dataSync()[0])
