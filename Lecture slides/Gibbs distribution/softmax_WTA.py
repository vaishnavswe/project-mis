#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Apr  5 20:46:47 2023

@author: anand
"""

import numpy as np
import matplotlib.pyplot as plt

def softmax(T, beta):
    Tmax = np.max(T)
    return np.exp(beta*(T - Tmax))/np.sum(np.exp(beta*(T - Tmax)))

K = 10   # Number of variables
M = 200 # Temperatures (inverse beta)

T = np.random.randn(K)  # Winner-Take-All T

beta = 0.7          # Initial temperature
beta_rate = 0.98    # Annealing schedule

energy_array = np.zeros([M])
partition_function_array = np.zeros([M])
free_energy_array = np.zeros([M])
entropy_array = np.zeros([M])
beta_array = np.zeros([M])
for k in range(0, M):
    v = softmax(T, beta)
    free_energy_array[k] = -1./beta * np.log(np.sum(np.exp(beta*T)))   # Free energy    
    energy_array[k] = -np.sum(T * v) # Computing the energy function for v
    entropy_array[k] = -np.sum(v * np.log(v))
    beta_array[k] = beta
    beta = beta/beta_rate            # Annealing 


plt.figure()
plt.plot(beta_array, entropy_array, label=r"$\mathrm{Entropy}\equiv -\sum_{\{s\}} \Pr(S=s) \log \Pr(S=s)$")
plt.xlabel(r"$\beta$")
plt.ylabel("Entropy")
plt.legend()
plt.savefig("WTA_entropy_plot.pdf")
plt.show()

plt.figure()
plt.plot(beta_array,energy_array, label=r"$E(v)=-\sum_{k=1}^{K} T_k v_k $")
plt.plot(beta_array,free_energy_array, label=r"$F\equiv -\frac{1}{\beta}\log \sum_{k=1}^{K} \exp\{\beta T_k\}$")
plt.xlabel(r"$\beta$")
plt.ylabel("Energy function and free energy")
plt.legend()
plt.savefig("WTA_free_energy_plot.pdf")
plt.show()


    