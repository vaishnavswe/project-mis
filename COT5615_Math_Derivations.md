# COT5615 math derivations

The project asks for three objects for each classifier. The **objective** measures the fit at the current weights. Its **gradient** describes the first-order change in that fit. Its **Hessian–vector product** describes how the gradient changes when the weights move in a specified direction. This last definition gives us a direct way to calculate an HVP.

## 1. Fix one notation

Let $P=D+1$ and place the bias last. Each augmented example $x_i$ is a column of length $P$. The design matrix $X$ has shape $N\times P$ and row $i$ is $x_i^\top$. Write $M=\operatorname{diag}(1,\ldots,1,0)$ for the bias mask. It is called $C$ in lecture. We reserve $C$ for scikit-learn’s parameter. In code, applying $M$ means zeroing the bias entry on a copy.

For binary classification $w,v\in\mathbb R^P$. For multiclass classification $W,V\in\mathbb R^{P\times K}$, one column per class. $V$ and $v$ are trial directions supplied by CG. Every objective sums the example losses and adds a single penalty. Assume $\lambda>0$.

## 2. Standard binary sigmoid

**From probability to loss.** Let $u_i=w^\top x_i$, $z_i=e^{u_i}/(1+e^{u_i})$ and $y_i\in\{0,1\}$. Then $\log z_i=u_i-\log(1+e^{u_i})$ and $\log(1-z_i)=-\log(1+e^{u_i})$. In the binary cross-entropy these give

$$
\begin{aligned}
\ell_i
&=-y_i\log z_i-(1-y_i)\log(1-z_i)\\
&=-y_i u_i+[y_i+(1-y_i)]\log(1+e^{u_i})\\
&=\log(1+e^{u_i})-y_i u_i,\\
E(w)&=\sum_i\ell_i+\tfrac{\lambda}{2}w^\top M w .
\end{aligned}
$$

**From score derivative to weight gradient.** Differentiating the softplus gives $e^{u_i}/(1+e^{u_i})=z_i$. Hence $\partial\ell_i/\partial u_i=z_i-y_i$. Since $\nabla_w u_i=x_i$, the chain rule multiplies this scalar by $x_i$. The symmetric quadratic penalty differentiates to $\lambda Mw$. Thus

$$
g=\sum_i x_i(z_i-y_i)+\lambda Mw=X^\top(z-y)+\lambda Mw .
$$

**From gradient to HVP.** Perturb $w$ to $w+t v$. The score derivative with respect to $t$ is $x_i^\top v$. The sigmoid derivative with respect to the score is $r_i=z_i(1-z_i)$. Together they give $\left.dz_i/dt\right|_{0}=r_i x_i^\top v$. Differentiate the gradient above in this direction:

$$
H_w[v]=\sum_i x_i r_i(x_i^\top v)+\lambda Mv
=X^\top\!\big(r\odot(Xv)\big)+\lambda Mv .
$$

Here $\odot$ multiplies entries with matching indices. To verify convexity, take the dot product with $v$. It is $\sum_i r_i(x_i^\top v)^2+\lambda\|Mv\|^2\ge0$. [Lecture 28](https://chatgpt.com/library?file_id=libfile_b4ecbd3f9a8881918e66c1a1871d4976&account_id=personal)

## 3. A binary activation and its matching convex loss

**Where the loss comes from.** For a differentiable strictly convex potential $\phi$ and an interior prediction $z$, the Bregman divergence is
$$
D_\phi(y,z)=\phi(y)-\phi(z)-\phi'(z)(y-z).
$$
The tangent is drawn at the prediction $z$ and evaluated at the label $y$. Set its slope to the score, $\phi'(z)=u$. If this derivative is invertible on the score range, $z=(\phi')^{-1}(u)=a(u)$ is the activation. In the conjugate $\phi^*(u)=\sup_s\{us-\phi(s)\}$, the maximizing interior $s$ solves $u=\phi'(s)$. Substituting $s=z$ gives $\phi^*(u)=uz-\phi(z)$. Now collect terms:

$$
D_\phi(y,z)=\phi(y)+\underbrace{\phi^*(u)-yu}_{\text{weight-dependent loss}} .
$$

When finite, $\phi(y)$ is constant during training. Differentiating $\phi^*(u)=u a(u)-\phi(a(u))$ gives $a(u)+u a'(u)-\phi'(a(u))a'(u)=a(u)$. This cancellation explains how to start from an activation directly. Choose a primitive $F$ with $F'=a$, then use $\ell_a(y,u)=F(u)-yu$. For sigmoid, $F(u)=\log(1+e^u)$. [Lecture 32](https://chatgpt.com/library?file_id=libfile_d8e20aab2c14819194f04fa26cbd597c&account_id=personal)

**Derivatives for the team’s choice.** Replace sigmoid by $a$ in the binary chain rule. With $u=Xw$,
$$
\begin{aligned}
E_a(w)&=\sum_i[F(u_i)-y_i u_i]+\tfrac{\lambda}{2}w^\top Mw,\\
g_a&=X^\top(a(u)-y)+\lambda Mw,\\
H_{a,w}[v]&=X^\top\!\big(a'(u)\odot(Xv)\big)+\lambda Mv .
\end{aligned}
$$
The directional curvature is $\sum_i a'(u_i)(x_i^\top v)^2+\lambda\|Mv\|^2$. A differentiable nondecreasing $a$ makes each term nonnegative. The HVP penalty is $\lambda Mv$ because it differentiates the masked gradient. This keeps the intercept treatment consistent throughout §3.2 of the writeup.

### A worked option the team can evaluate

One possible alternative to the provided arctan example is
$$
a(u)=\tfrac12\left(1+\frac{u}{\sqrt{1+u^2}}\right).
$$
Since $|u|<\sqrt{1+u^2}$, its output is in $(0,1)$. The quotient derivative and a primitive are
$$
\begin{aligned}
a'(u)&=\tfrac12\left[(1+u^2)^{-1/2}-u^2(1+u^2)^{-3/2}\right]
      =\frac{1}{2(1+u^2)^{3/2}},\\
F(u)&=\tfrac12\left(u+\sqrt{1+u^2}\right).
\end{aligned}
$$
Differentiating $F$ recovers $a$. As $u\to-\infty$, $F(u)\to0$, so $F$ also equals the improper integral specified in §3.2. If you want to derive this option starting from a potential, use $\phi(z)=-\sqrt{z(1-z)}$ on $[0,1]$. Its derivative is $(2z-1)/(2\sqrt{z(1-z)})$. Substituting $z=a(u)$ gives $\phi'(z)=u$, and both hard-label endpoint values of $\phi$ are zero.

At $u=0$, $a'(0)=1/2$ versus $1/4$ for sigmoid. In the tails $a'(u)$ decays like $1/(2|u|^3)$, while sigmoid curvature decays exponentially. These are reasons to inspect the measured curvature and CG counts. They do not determine in advance which solver run will finish sooner.

**If your team chooses the writeup’s arctan example.** Its left tail behaves as $1/(\pi|u|)$, so the integral starting at $-\infty$ in §3.2 diverges. A finite score-space primitive anchored at zero is
$$
F_0(u)=u/2+\big[u\arctan u-\tfrac12\log(1+u^2)\big]/\pi.
$$
It satisfies $F_0'=1/2+\arctan(u)/\pi$, with curvature $1/[\pi(1+u^2)]$. State the anchor if you use it. The resulting score-space loss is convex, but the corresponding primal potential has infinite endpoint values at hard labels. This matters if you claim a finite hard-label divergence. The worked option above avoids that issue. [Project writeup, §3.2](https://chatgpt.com/library?file_id=libfile_64b703582d0081919b06fed5eaccde87&account_id=personal)

### Arctan activation used in our implementation (Writeup §3.2)

We use $a(u)=\tfrac12+\arctan(u)/\pi$. Its left tail behaves like
$1/(\pi|u|)$, so the integral from $-\infty$ in the project writeup
diverges for this activation. We define $F_0(u)=\int_0^u a(t)\,dt$.

Integration by parts gives
$\int_0^u\arctan(t)\,dt=u\arctan(u)-\tfrac12\log(1+u^2)$, so

$$
F_0(u)=\frac{u}{2}
+\frac{u\arctan(u)-\tfrac12\log(1+u^2)}{\pi}.
$$

**From the loss to the gradient.** For one example, let
$u_i=w^\top x_i$ and $\ell_i=F_0(u_i)-y_i u_i$. Differentiating the
primitive gives

$$
F_0'(u)
=\frac12+\frac1\pi\left(\arctan u+
\frac{u}{1+u^2}-\frac{u}{1+u^2}\right)
=\frac12+\frac{\arctan u}{\pi}=a(u).
$$

Thus $d\ell_i/du_i=a(u_i)-y_i$. Since $\nabla_w u_i=x_i$, the chain
rule gives the per-example gradient $x_i[a(u_i)-y_i]$.

**From the gradient to the Hessian–vector product.** Perturbing $w$ to
$w+tv$ changes the score at rate $x_i^\top v$. Differentiating the
per-example gradient in that direction gives
$x_i a'(u_i)(x_i^\top v)$, where $a'(u)=1/[\pi(1+u^2)]$.

Summing over the examples and adding the masked regularization terms gives

$$
\begin{aligned}
E_{\mathrm{atan}}(w)
&=\sum_i [F_0(u_i)-y_i u_i]+\frac{\lambda}{2}w^\top Mw,\\
\nabla E_{\mathrm{atan}}(w)
&=X^\top\big(a(Xw)-y\big)+\lambda Mw,\\
H_{\mathrm{atan},w}[v]
&=X^\top\big(a'(Xw)\odot(Xv)\big)+\lambda Mv.
\end{aligned}
$$

The mask $M$ excludes the final bias coordinate from regularization.
For any direction $v$, the directional curvature is

$$
v^\top H_{\mathrm{atan},w}[v]
=\sum_i a'(u_i)(x_i^\top v)^2+\lambda\|Mv\|^2\ge 0.
$$

Both terms are nonnegative because $a'(u_i)>0$ and $\lambda>0$.
Therefore, the objective is convex.

[Project writeup, §3.2](https://chatgpt.com/library?file_id=libfile_64b703582d0081919b06fed5eaccde87&account_id=personal)

## 4. Multiclass softmax

Each $y_i$ is a one-hot vector of length $K$. For one example let $u=W^\top x$, $T=\sum_j e^{u_j}$, and $z_k=e^{u_k}/T$. The negative log probability assigned to the true class is

$$
-\sum_k y_k\log z_k=-y^\top u+\left(\sum_k y_k\right)\log T=\log T-y^\top u .
$$

The full $E(W)$ sums this expression and adds $\lambda\|MW\|_F^2/2$. Differentiate $\log T$ with respect to $u_k$ to get $z_k$. Subtract $y_k$ to obtain the score gradient $z-y$.

**Weight gradient.** Each class weight $w_k$ influences its own score through $u_k=w_k^\top x$. Column $k$ therefore receives $x(z_k-y_k)$. Stack the columns and sum all examples. With $Z,Y$ of shape $N\times K$,
$$
G=\sum_i x_i(z_i-y_i)^\top+\lambda MW=X^\top(Z-Y)+\lambda MW .
$$

**How one score changes every probability.** The quotient rule gives
$$
\frac{\partial z_k}{\partial u_j}
=\frac{\mathbf1_{k=j}e^{u_k}T-e^{u_k}e^{u_j}}{T^2}
=z_k(\mathbf1_{k=j}-z_j).
$$
The diagonal entries are $z_k(1-z_k)$ and the off-diagonal entries are $-z_kz_j$. Together this is $S_i=\operatorname{diag}(z_i)-z_i z_i^\top$.

**Apply the Hessian to a proposed perturbation $V$.** At example $i$, changing $W$ to $W+tV$ changes the score in direction $q_i=V^\top x_i$. Differentiating its probabilities gives $S_i q_i$. In the gradient only $z_i$ and the penalty depend on $W$, so
$$
H_W[V]=\sum_i x_i(S_i V^\top x_i)^\top+\lambda MV.
$$
To compute this formula without storing $S_i$, expand its two terms:
$$
S_i q_i=z_i\odot q_i-z_i(z_i^\top q_i)
=z_i\odot(q_i-\mathbf1\, z_i^\top q_i).
$$
In one batch form $A=XV$, set $m_i=\sum_k Z_{ik}A_{ik}$, and set $R_{ik}=Z_{ik}(A_{ik}-m_i)$. The final result is $X^\top R+\lambda MV$, which has the same shape as $V$.

**Convexity and the gauge.** For any $q$, write $\mu=z_i^\top q$. Then $q^\top S_iq=\sum_k z_{ik}q_k^2-\mu^2=\sum_k z_{ik}(q_k-\mu)^2\ge0$. Summing at $q_i=V^\top x_i$ and adding $\lambda\|MV\|_F^2$ gives nonnegative directional curvature. Setting $q=\mathbf1$ gives zero because all components equal their weighted mean. Indeed $S_i\mathbf1=0$, as expected from softmax invariance to a shared score shift.

Impose $W\mathbf1=0$ by subtracting the mean class column from each class column. Apply the same projection to search directions. The data loss is invariant to a common class shift. The penalty favors centered feature weights and leaves a common intercept shift free. Thus choosing centered weights is compatible with minimizing the regularized objective. [Lecture 34, pp. 4–12](https://chatgpt.com/library?file_id=libfile_bbe23b672cb48191a606adaecc9ce682&account_id=personal)

## 5. Turn these derivatives into a Newton step

Holding the current parameters fixed, the local quadratic in the proposed change $d$ is $E+\langle g,d\rangle+\tfrac12\langle d,H[d]\rangle$. The derivative with respect to $d$ is $g+H[d]$, since the Hessian is symmetric. Setting it to zero yields $H[d]=-g$. For matrix parameters $\langle A,B\rangle=\sum_{jk}A_{jk}B_{jk}$.

CG uses the operator derived above to approximate $d$. Check $\langle g,d\rangle<0$. Starting at $\alpha=1$, shorten the step until $E(\theta+\alpha d)\le E(\theta)+c\alpha\langle g,d\rangle$, with $0<c<1$. Recompute the derivatives at the accepted weights. The [Implementation Plan](COT5615_Implementation_Plan.md) turns this calculation into a solver.
