# Optimization Lab

My personal space for learning and researching optimization. I implement optimizers from scratch, compare them on classic test problems, and try to understand *why* they behave the way they do, not only which one wins.

## Why this repo

My background is in deep learning and telecommunications engineering. I have worked with momentum, Nesterov, and adaptive methods like Adam, but mostly as tools. I want to understand them better, and to explore other families of optimization that I have not worked with yet. This repo is where I document that process with reproducible experiments.

## What is here so far

- **Rosenbrock benchmark** (`rosenbrock_optimizers.ipynb`): SGD, Momentum, Nesterov, AdaGrad, RMSProp, Adam, and Lion, all implemented from scratch with NumPy. The notebook looks at:
  - trajectories over the contour plot
  - loss vs. iterations
  - different starting points
  - noisy gradients
  - sensitivity to the learning rate

## Research directions (planned)

I want to expand the repo step by step in these directions:

1. **Loss landscapes**: saddle points, flat vs. sharp minima, and sharpness-aware methods such as SAM
2. **Newer optimizers**: AdamW, Lion, Muon, and second-order ideas (Newton's method, K-FAC, Shampoo)
3. **Gradient-free optimization**: Bayesian optimization, genetic algorithms, particle swarm
4. **Neural network benchmarks**: comparing optimizers on small vision tasks
5. **Applied optimization**: routing and scheduling problems related to mobility and transportation
6. **Multi-objective optimization**: trade-offs such as accuracy vs. speed vs. memory

## How I work

- Every method is implemented from scratch first, so I understand it before using a library version.
- Each experiment answers a specific question and ends with a short written conclusion.
- Results should be reproducible: fixed seeds and clearly stated settings.

## Notes and limitations

The learning rates in the current notebook are hand-tuned for the Rosenbrock function and are not claimed to be optimal. Conclusions from one test function should not be generalized to other problems, which is one reason I plan to add more benchmarks.

## Running the notebooks

The notebooks run on Google Colab with the default CPU runtime, since they only use NumPy and Matplotlib. Upload the notebook and run all cells.
