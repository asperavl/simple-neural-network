# Neural Network From Scratch (NumPy)

## Overview
This project implements a small feedforward neural network **from scratch using NumPy**, without relying on machine learning frameworks. The goal was to understand how neural networks learn at a mechanistic level by explicitly implementing the forward pass, loss computation, and backpropagation.

The network is trained on a toy dataset consisting of **normalized height and weight values**, with the task of predicting a binary label representing sex/gender (`0 = male`, `1 = female`). The focus of this project is not predictive performance, but understanding **training dynamics, gradient behavior, and optimization failure modes**.

The entire implementation is intentionally kept in a single Python file to make the full forward and backward pass easy to follow end-to-end.

---

## Model Architecture
- Input layer: 2 features (height, weight)
- Hidden layer: 2 neurons with sigmoid activation
- Output layer: 1 neuron with sigmoid activation
- Loss function: Mean Squared Error (MSE)
- Optimization: Gradient descent with manually derived gradients

All weights, biases, and gradients are explicitly defined and updated using the chain rule.

---

## Dataset
The dataset consists of four samples:
- Features: normalized height and weight values
- Labels: binary indicator of sex/gender  
  - `0` → male  
  - `1` → female  

The dataset is intentionally small to keep training behavior easy to inspect and reason about.

---

## Training Procedure
Training is performed using gradient descent for a fixed number of epochs. During training:
- A forward pass computes predictions
- The loss is computed using MSE
- Gradients are calculated manually via backpropagation
- Weights and biases are updated using a fixed learning rate

The total loss across the dataset is recorded at the end of each epoch and plotted to visualize training behavior.

---

## Experiments: Effect of Learning Rate

To build intuition for optimization dynamics, the network was trained using three different learning rates.

### Learning Rate = 1.0
![Loss curve with learning rate 1.0](figures/loss_lr_1.0.png)

With a very high learning rate, the loss rapidly dropped and then remained constant at 0.00 after approximately 400 epochs. Large parameter updates pushed sigmoid activations into their saturated regime, causing gradients to vanish and training to effectively stop. Although the loss appeared optimal, learning had stalled rather than converged meaningfully.

---

### Learning Rate = 0.1
![Loss curve with learning rate 0.1](figures/loss_lr_0.1.png)

A moderate learning rate resulted in stable training with a smooth decrease in loss, indicating a balance between convergence speed and stability.

---

### Learning Rate = 0.01
![Loss curve with learning rate 0.01](figures/loss_lr_0.01.png)

With a smaller learning rate, training remained stable but progressed more slowly due to smaller gradient updates.

---

## Key Takeaways
- Large learning rates can lead to **activation saturation** and **vanishing gradients**, giving the illusion of convergence while halting learning.
- Smaller learning rates improve stability but slow down optimization.
- Implementing backpropagation manually exposes how gradients flow through the network and where learning can fail.

---

## Limitations
- The implementation is not vectorized and does not scale beyond toy examples.
- MSE is suboptimal for binary classification but was used here for simplicity.
- The dataset is extremely small and not representative of real-world tasks.

---

## Future Work
- Replace MSE with binary cross-entropy loss
- Vectorize the implementation for cleaner and more general code
- Experiment with different activation functions
- Explore behavior on larger synthetic datasets

---

## Acknowledgment
This project was built as a learning exercise. External tutorials and references were used to understand the fundamentals of neural networks and backpropagation, but the implementation, experiments, and analysis were written independently to develop intuition about training dynamics and failure modes.
