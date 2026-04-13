# Adaptive RBNN using Particle Swarm Optimization

This repository contains the MATLAB implementation for the paper:

**Arshad Afzal**,  
**An Adaptive Scheme for Neuron Center Selection to Design an Efficient Radial Basis Neural Network Using PSO**  
Mathematics, 2026, **14**(3), 469.

## Paper
- Journal page: https://www.mdpi.com/2227-7390/14/3/469
- DOI: https://doi.org/10.3390/math14030469

## Overview
This repository provides MATLAB code for training and testing a Radial Basis Neural Network (RBNN) using Particle Swarm Optimization (PSO) for adaptive neuron center selection.

## Files
- `rbnn_pso.m` - training function
- `mse_pso.m` - objective function for PSO
- `rbf.m` - Gaussian radial basis function
- `predict.m` - prediction function

## Inputs
- `X` - normalized input feature matrix (N × d), scaled to [0,1] using min-max normalization
- `Y` - target output vector (N × 1)
- `gamma` and `tol` - Network parameter (Learn using a validation set)

## Usage
```matlab
stats = rbnn_pso(X, Y, gamma, tol, pop, Maxiter);
yhat = predict(stats, Xtest);
```

## Citation

If you use this code in your research, please cite the following paper:

Afzal, A. An Adaptive Scheme for Neuron Center Selection to Design an Efficient Radial Basis Neural Network Using PSO. Mathematics 2026, 14, 469.  
https://doi.org/10.3390/math14030469

### BibTeX

```bibtex
@article{Afzal2026,
  author  = {Afzal, Arshad},
  title   = {An Adaptive Scheme for Neuron Center Selection to Design an Efficient Radial Basis Neural Network Using PSO},
  journal = {Mathematics},
  volume  = {14},
  number  = {3},
  pages   = {469},
  year    = {2026},
  doi     = {10.3390/math14030469}
}
