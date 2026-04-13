# Adaptive RBNN using Particle Swarm Optimization

This repository contains the MATLAB implementation for the paper:

**Arshad Afzal**,  
**“An Adaptive Scheme for Neuron Center Selection to Design an Efficient Radial Basis Neural Network Using PSO”**  
*Mathematics*, 2026, **14**(3), 469.

## Paper
- Journal page: https://www.mdpi.com/2227-7390/14/3/469
- DOI: https://doi.org/10.3390/math14030469

## Overview
This repository provides MATLAB code for training and testing a Radial Basis Neural Network (RBNN) using Particle Swarm Optimization (PSO) for adaptive neuron center selection.

## Files
- `src/rbnn_pso.m` - training function
- `src/mse_pso.m` - objective function for PSO
- `src/rbf.m` - Gaussian radial basis function
- `src/predict.m` - prediction function
- `src/example.m` - example script

## Inputs
- `X` - normalized input feature matrix (N × d), scaled to [0,1] using min-max normalization
- `Y` - target output vector (N × 1)

## Usage
```matlab
stats = rbnn_pso(X, Y, gamma, tol, pop, Maxiter);
yhat = predict(stats, Xtest);
