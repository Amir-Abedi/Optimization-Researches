# Optimization Lab

My personal space for learning and researching optimization. I implement optimizers from scratch, compare them on classic test problems, and try to understand *why* they behave the way they do, not only which one wins.

## Why this repo

My background is in deep learning and telecommunications engineering. I have worked with momentum, Nesterov, and adaptive methods like Adam, but mostly as tools. I want to understand them better, and to explore other families of optimization that I have not worked with yet. This repo is where I document that process with reproducible experiments.

## What is here so far

Both notebooks use the same seven optimizers (SGD, Momentum, Nesterov, AdaGrad, RMSProp, Adam, Lion), all implemented from scratch with NumPy, with the same `step(p, g)` interface.

- **Rosenbrock benchmark** (`Rosenbrock_Gradient_Descent.ipynb`): a narrow curved valley with its minimum at (1, 1). The notebook looks at:
  - trajectories over the contour plot
  - loss vs. iterations
  - different starting points
  - noisy gradients
  - sensitivity to the learning rate
- **MNIST benchmark** (`MNIST_Optimizers.ipynb`): the same optimizers train a small neural network (784-128-10, ReLU, softmax) with hand-written backpropagation, checked against numerical gradients. The notebook looks at:
  - a learning-rate search with the same budget for every optimizer (5 values, 3 epochs, scored on a validation set)
  - a 10-epoch comparison of training loss, validation loss and validation accuracy
  - 3 seeds, with test accuracy reported as mean ± std, plus time per epoch and epochs to reach 97% validation accuracy
  - an interactive cell to inspect what each trained model predicts for a single test image

**Main MNIST result (3 seeds, test accuracy):** Nesterov 97.95%, Momentum 97.89%, RMSProp 97.82%, Adam 97.64%, SGD 97.59%, Lion 97.47%, AdaGrad 97.41%. The gaps between neighbouring methods are often close to one standard deviation (about 0.1%), so only the top and bottom of the ranking are clearly different.

## Research directions (planned)

I want to expand the repo step by step in these directions:

1. **Loss landscapes**: saddle points, flat vs. sharp minima, and sharpness-aware methods such as SAM
2. **Newer optimizers**: AdamW, Lion, Muon, and second-order ideas (Newton's method, K-FAC, Shampoo)
3. **Gradient-free optimization**: Bayesian optimization, genetic algorithms, particle swarm
4. **Neural network benchmarks**: extend the MNIST study to harder vision tasks (e.g. Fashion-MNIST, CIFAR-10), deeper networks and learning-rate schedules
5. **Applied optimization**: routing and scheduling problems related to mobility and transportation
6. **Multi-objective optimization**: trade-offs such as accuracy vs. speed vs. memory

## How I work

- Every method is implemented from scratch first, so I understand it before using a library version.
- Each experiment answers a specific question and ends with a short written conclusion.
- Results should be reproducible: fixed seeds and clearly stated settings. On MNIST, every optimizer starts from the same initial weights and sees the mini-batches in the same order.
- Learning rates should be searched with an equal budget for each optimizer, not hand-picked, whenever the problem is expensive enough to need it.

## Notes and limitations

- The learning rates in the Rosenbrock notebook are hand-tuned for that function and are not claimed to be optimal.
- On MNIST the learning rate is chosen from a coarse 5-value grid with only 3 epochs, using one seed, so the "best" value is approximate. The grid is also not identical across optimizers.
- Only one small network (one hidden layer) and 10 epochs are used, with 3 seeds. Small differences between optimizers are within noise.
- Conclusions from these two problems should not be generalized to other problems, which is one reason I plan to add more benchmarks.

## Running the notebooks

Both notebooks run on Google Colab or Kaggle with the default CPU runtime, since they only use NumPy and Matplotlib. Upload the notebook and run all cells.

The MNIST notebook needs to download the dataset. It tries Keras, torchvision, a GitHub mirror and OpenML in order, so internet access must be on. A full run (7 optimizers, 5 learning rates, 3 seeds) takes roughly 15 minutes on CPU.
