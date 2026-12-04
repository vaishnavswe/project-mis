#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Oct 27 21:23:36 2020

@author: anand
"""

# The Bregman divergence
import numpy as np
import matplotlib.pyplot as plt
from plotly.offline import plot
import plotly.graph_objects as go
x = np.linspace(0.001, 3, 100)
y = x * np.log(x)
plt.plot(x, y, label = r"$f(x)=x\log(x)$")
plt.plot(x, x-1, label = r"$y = x-1$")
plt.arrow(2.5, 2.5-1, 2.5-2.5, 2.5*np.log(2.5)-(2.5-1), color = "black")
plt.arrow(0.1, (0.1-1), 0.1-0.1, 0.1*np.log(0.1)-(0.1-1), color = "black")
plt.xlabel("$x$")
plt.legend()
plt.show()
x = np.linspace(0.001, 3, 100)
y = -1 * np.log(x)
plt.plot(x, y, label = r"$f(x)=-\log(x)$")
plt.plot(x, -(x-1), label = r"$y = -(x-1)$")
plt.arrow(2.5, -(2.5-1), 2.5-2.5, -np.log(2.5)+(2.5-1), color = "black")
plt.arrow(0.01, -(0.01-1), 0.01-0.01, -np.log(0.01)+(0.01-1), color = "black")
plt.xlabel("$x$")
plt.legend()
plt.show()
x = np.linspace(0.001, 4, 100)
y = np.linspace(0.1, 8, 100)
x_arr, y_arr = np.meshgrid(x, y)
# f(y) = ylogy
bregman_xlogx = x_arr * np.log(x_arr/y_arr) - x_arr + y_arr
fig = plt.figure()
ax = plt.axes(projection="3d")
ax.plot_surface(x_arr, y_arr, bregman_xlogx)
ax.set_xlabel(r"$x$")
ax.set_ylabel(r"$y$")
ax.set_zlabel(r"$x\log(\frac{x}{y})-x+y$")
plt.show()
fig = go.Figure(data=[go.Surface(z = bregman_xlogx, x=x_arr, y=y_arr)])
plot(fig)
#fig.show()
x = np.linspace(0.1, 20, 100)
y = np.linspace(0.1, 100, 100)
x_arr, y_arr = np.meshgrid(x, y)
# f(y) = -logy
bregman_logx = np.log(y_arr/x_arr) + (x_arr/y_arr-1)
fig = plt.figure()
ax = plt.axes(projection="3d")
ax.plot_surface(x_arr, y_arr, bregman_logx)
ax.set_xlabel(r"$x$")
ax.set_ylabel(r"$y$")
ax.set_zlabel(r"$log(y/x)+x/y-1$")
plt.show()
fig = go.Figure(data=[go.Surface(z = bregman_logx, x=x_arr, y=y_arr)])
plot(fig)


