#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Apr  5 20:46:47 2023

@author: anand
"""

import numpy as np
import itertools
import matplotlib.pyplot as plt

def energy_function(J, v):
    h = np.diag(J)
    energy = -0.5*v.T @ J @ v -h @ (v - 0.5*v**2)   # Energy function is cultural 
    return energy

N = 5   # Number of variables
M = 175 # Temperatures (inverse beta)

J = np.random.randn(N,N)
J = (J+J.T)/2   # Symmetric synapses (not the same as in ppt since diagonal is non-zero)
h = np.diag(J)  # Neuron self potential

v = 2.0*np.random.rand(N)-1 # Initial condition for expected values of s

s_cs = np.array(list(itertools.product([-1, 1], repeat=N))) # Configuration space (2^N)

beta = 0.3          # Initial temperature
beta_rate = 0.98    # Annealing schedule
energy_array = np.zeros([M])
partition_function_array = np.zeros([M])
probability_array = np.zeros([M, 2**N])
free_energy_array = np.zeros([M])
entropy_array = np.zeros([M])
beta_array = np.zeros([M])
for k in range(0,M):
    v = np.tanh(beta*(J @ v + h @ (1-v)))   # Heuristic: Setting v 
    partition_function_array[k] = 0.0
    for i in range(0,2**N): # Configuration space summation
        probability_array[k, i] = np.exp(-beta*energy_function(J, s_cs[i]))
        partition_function_array[k] += np.exp(-beta*energy_function(J, s_cs[i]))
    probability_array[k] /= partition_function_array[k] # Normalizing the probability
    free_energy_array[k] = -1./beta * np.log(partition_function_array[k])   # Free energy    
    energy_array[k] = energy_function(J, v) # Computing the energy function for v
    for i in range(0,2**N): # Configuration space summation for the entropy
        entropy_array[k] = -np.sum(probability_array[k]*np.log(probability_array[k]))
    beta_array[k] = beta
    beta = beta/beta_rate# Annealing 
    


plt.figure()
plt.plot(beta_array, entropy_array, label=r"$\mathrm{Entropy}\equiv -\sum_{\{s\}} \Pr(S=s) \log \Pr(S=s)$")
plt.xlabel(r"$\beta$")
plt.ylabel("Entropy")
plt.legend()
#plt.savefig("spin_glass_entropy_plot.pdf")
plt.show()

plt.figure()
plt.plot(beta_array,energy_array, label=r"$E(v)=-\frac{1}{2}\sum_{ij}J_{ij}v_{i}v_{j}-\sum_{i}h_{i}v_{i}$")
plt.plot(beta_array,free_energy_array, label=r"$F\equiv -\frac{1}{\beta}\log \sum_{\{s\}}\exp\{-\beta E(s)\}$")
plt.xlabel(r"$\beta$")
plt.ylabel("Energy function and free energy")
plt.legend()
#plt.savefig("spin_glass_free_energy_plot.pdf")
plt.show()


    