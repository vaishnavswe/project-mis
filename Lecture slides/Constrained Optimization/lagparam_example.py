#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jan 19 19:51:17 2022

@author: anand
"""

import numpy as np
from matplotlib import pyplot as plt
from math import pi

# Setting up the ellipse constraint
# The constraint is x'^2/a^2+y'^2/b^2 = 1
a = 6
asq = a*a
b = 3
bsq = b*b
T = 100 # number of points on the ellipse
t = np.linspace(0, 2*pi, T)
alpha = pi/6
xp = a*np.cos(t)
yp = b*np.sin(t)
x = xp*np.cos(alpha)+yp*np.sin(alpha)   # The x' in the legend refers to this
y = -xp*np.sin(alpha)+yp*np.cos(alpha)  # The y' in the legend refers to this

# Setting up the circle objective
N = 21  # number of points on the circle objective
ti = np.linspace(0, 2*pi, N)
xap = a*np.cos(ti)
ybp = b*np.sin(ti)
xa = xap*np.cos(alpha)+ybp*np.sin(alpha)
yb = -xap*np.sin(alpha)+ybp*np.cos(alpha)
rab = np.sqrt(xa*xa+yb*yb)

# The objective function is 1/2(x^2+y^2)
# The solution to the problem
if a > b:
    xc = b*np.cos(t)
    yc = b*np.sin(t)
    radiusq = b*b
else:
    xc = a*np.cos(t)
    yc = a*np.sin(t)
    radiusq = a*a

gradx = xa     # Very very deceptive. Please spend time on this line and the next
grady = yb


# All plots
x_co = np.linspace(-2,2,20)
xx, yy = np.meshgrid(x_co,x_co)
f = (xx**2+yy**2)/2
gradxco = xx
gradyco = yy
plt.figure()
plt.contour(xx, yy, f, extend = "both")
plt.xlabel(r"$x$")
plt.ylabel(r"$y$")
plt.quiver(xx, yy, gradxco, gradyco)
plt.axis("equal")
plt.savefig("levelsets_gradient_circle.pdf")
plt.show()

# The objective function f(x) and the constraint curve h(x)
range_x = np.abs(np.max(x)-np.min(x))
range_y = np.abs(np.max(y)-np.min(y))
perange = 0.4
plt.figure()
plt.plot(x, y, label = r"$\frac{{x^2}}{{{}}}$".format(asq)
         +r"$+\frac{{y^2}}{{{}}}$".format(bsq)+"$=1$")
plt.axis('equal')
plt.xlim(np.min(x)-perange*range_x,np.max(x)+perange*range_x)
plt.ylim(np.min(y)-perange*range_y,np.max(y)+perange*range_y)
plt.quiver(xa, yb, gradx, grady, color = "brown")
for i in range(0,N):
    plt.plot([0,xa[i]], [0, yb[i]], 'c--')
    xabc = rab[i]*np.cos(t)
    yabc = rab[i]*np.sin(t)
    plt.plot(xabc, yabc, color="lightgrey",linewidth="0.5")
plt.plot(xc, yc, color="red", label = "$x^2+y^2-$"+"{:.2f}".format(radiusq)+"$=0$")
plt.plot(0, 0, "ok")
plt.xlabel("$x$")
plt.ylabel("$y$")
plt.legend()
plt.savefig("lagparam_ellipse.pdf")
plt.show()