# COT 5615 report writing guide

Use these headings to organize your final report. Under each heading, turn the prompts into your own explanation and use the equations, tables, and measurements as evidence. The headings below are a suggested report structure. The revised project writeup defines the deliverables in §7 and the grading rubric in §8.

Keep the notation consistent across the derivations and implementation. Here, $x_n$ includes a final $1$ for the bias. The matrix $C$ in the lecture equations is the bias mask. Write $C_{\mathrm{sk}}$ for scikit-learn’s inverse regularization strength wherever the two appear near each other.

## 1. Setup and datasets

Open with one or two sentences explaining that your team trained a binary sigmoid model, a binary arctan model, and a multiclass softmax model using a shared matrix-free Newton–CG solver.

Use the following table to explain the four tasks. Each class-count list is in ascending label order.

| Task | Models | Training class counts | Test class counts | Feature dimensions before → after bias |
| --- | --- | --- | --- | ---: |
| Digits 0 vs. 1 | Sigmoid, arctan | 142, 146 | 36, 36 | 64 → 65 |
| Breast Cancer Wisconsin | Sigmoid, arctan | 170, 285 | 42, 72 | 30 → 31 |
| Digits, ten classes | Softmax | 142, 146, 142, 146, 145, 145, 145, 143, 139, 144 | 36, 36, 35, 37, 36, 37, 36, 36, 35, 36 | 64 → 65 |
| Wine, three classes | Softmax | 47, 57, 38 | 12, 14, 10 | 13 → 14 |

Explain the order in **§2 and §6.1**:

1. Split each task into stratified 80/20 training and test sets using seed 42. All solvers on a task use the same split.
2. Fit each feature’s mean and scale on the training rows and reuse those values on the test rows.
3. Append the bias column of ones after scaling. Put $b$ at the end of $w$, or $b_k$ in the last row of column $k$ of $W$.
4. Use summed training losses and $\lambda=1$. Define $C=\mathrm{diag}(1,\ldots,1,0)$ and explain that it removes the bias component from the penalty. Here $X$ has one augmented example per row.

Code to consult: datasets.py for the split and scaling, main.py and softmax.py for the last-coordinate penalty.

## 2. Model derivations

For each model, work in this order: start with the score and per-example loss, take derivatives in score space, apply the chain rule to the weights, then give the matrix-free HVP and explain convexity.

### 2.1 Standard binary sigmoid

Use **writeup §3.1 and Lecture 30, slides 7–9**. Let $u_n=w^\top x_n$ and $z_n=\sigma(u_n)=1/(1+e^{-u_n})$. Write the objective in the lecture’s form:

$$
E_{\mathrm{LR}}(w)=
\sum_{n=1}^{N}\left[\log(1+e^{u_n})-y_nu_n\right]
+\frac{\lambda}{2}w^\top Cw .
$$

- Show that the derivative of softplus is $z_n$, so the first score derivative is $z_n-y_n$. The second is $r_n=z_n(1-z_n)$. Let $R$ be diagonal with entries $r_n$.
- Multiply each score derivative by $x_n$, sum, and differentiate the penalty to obtain $g=X^\top(z-y)+\lambda Cw$.
- Perturb $w$ by $tv$ and take the derivative of $g$ at $t=0$. The scores change at rate $Xv$, giving $Hv=X^\top R(Xv)+\lambda Cv$. Describe the code as multiplying $Xv$ elementwise by the vector of $r_n$, followed by multiplication by $X^\top$.
- Use $v^\top Hv=\sum_n r_n(x_n^\top v)^2+\lambda v^\top Cv\ge0$ to establish convexity.
- Name the numerical choices: softplus uses **np.logaddexp(0.0, u)** and sigmoid uses sign-specific formulas to keep the exponent nonpositive.

### 2.2 Binary arctan

Use **writeup §3.2**. Define $a(u)=\tfrac12+\arctan(u)/\pi$ and $a'(u)=1/[\pi(1+u^2)]>0$. Show the finite primitive actually used:

$$
F(u)=\int_0^u a(t)\,dt=
\frac u2+\frac{u\arctan(u)-\tfrac12\log(1+u^2)}{\pi}.
$$

- Explain the lower limit. In the negative tail $a(t)\sim 1/(\pi|t|)$, so its integral from $-\infty$ diverges. The implementation defines a finite primitive with $F(0)=0$. Differentiating it gives exactly $a(u)$.
- Use $\ell_n=F(u_n)-y_nu_n$ and add the same masked penalty as sigmoid. Show the first and second score derivatives $a(u_n)-y_n$ and $a'(u_n)$.
- Define $D_a$ as the diagonal matrix of $a'(u_n)$. State $g=X^\top(a(Xw)-y)+\lambda Cw$ and $Hv=X^\top D_a(Xv)+\lambda Cv$. Explain the role of the bias mask in both derivatives.
- Prove convexity from $v^\top Hv=\sum_n a'(u_n)(x_n^\top v)^2+\lambda v^\top Cv\ge0$.
- Explain that the absolute arctan objective on a different loss scale can be negative. Compare the two models using accuracy and probability metrics, and compare objective progress within each model.

### 2.3 Multiclass softmax

Use **writeup §4.1 and Lecture 34, slides 2–9**. Specify that $W$ has one column per class, $u_n=W^\top x_n$, and $z_n$ and $y_n$ are vectors of softmax probabilities and one-hot labels. Stack their transposes into the rows of $Z$ and $Y$.

$$
E_{\mathrm{MC}}(W)
=\sum_n\left[\log\left(\sum_k e^{u_{nk}}\right)-y_n^\top u_n\right]
+\frac{\lambda}{2}\mathrm{tr}(W^\top CW).
$$

1. Let $m_n=\max_k u_{nk}$ and compute the two loss terms using $u_n-m_n\mathbf 1$. The shared shift cancels because $y_n^\top\mathbf 1=1$.
2. Differentiate with respect to the logits to get $z_n-y_n$. For the weights, the contribution of row $n$ is $x_n(z_n-y_n)^\top$, so $G=X^\top(Z-Y)+\lambda CW$.
3. Derive the score Jacobian using $\partial z_{ni}/\partial u_{nj}=z_{ni}(\delta_{ij}-z_{nj})$. The writeup calls the matrix $J_n=\mathrm{diag}(z_n)-z_nz_n^\top$. Lecture 34 calls it $S_n$.
4. For a matrix direction $V$, compute $v_n=V^\top x_n$ and the vector $q_n=z_n\odot[v_n-\mathbf 1(z_n^\top v_n)]$. Stack $q_n^\top$ as rows of $Q$. The HVP is $X^\top Q+\lambda CV$. Explain that this calculation applies the Jacobian through products and sums.
5. Show that $v_n^\top J_n v_n=\sum_k z_{nk}v_{nk}^2-(\sum_k z_{nk}v_{nk})^2$ is a weighted variance. Together with $\lambda\,\mathrm{tr}(V^\top CV)\ge0$, this establishes convexity.
6. A shared shift across the class scores preserves probabilities. Explain the gauge $W\mathbf 1=0$ and the projection $P(A)=A-(A\mathbf 1)\mathbf 1^\top/K$. The project computes the projected gradient and applies $P(H[P(V)])$ during CG. The feature penalty favors zero class-mean feature weights, and a shared bias shift is redundant and unpenalized.

## 3. Newton–CG method

Use **writeup §5, Lectures 28–29, and newton_cg.py**. Show the local quadratic in a trial direction $v$, $E(\theta)+g^\top v+\tfrac12v^\top Hv$, and derive the Newton equation $Hv=-g$ by stationarity. For the matrix model, interpret inner products as Frobenius inner products.

| Part of the algorithm | What to describe in the report |
| --- | --- |
| Inner CG solve | Approximate $Hv=-g$ with the current Hessian operator held fixed. Use a cap of 100 CG iterations and a residual criterion $\lVert Hv+g\rVert\le10^{-3}\lVert g\rVert$. |
| CG curvature safeguard | Stop the inner iteration when its trial direction has nonpositive or nonfinite curvature. If the returned Newton direction gives a nonfinite or nonnegative slope, use $-g$. |
| Armijo | Start at $\alpha=1$, halve it, and accept a finite value satisfying $E(\theta+\alpha v)\le E(\theta)+10^{-4}\alpha\,g^\top v$. The fit exits with a line-search failure if the search drops below $10^{-12}$. |
| Outer stopping | Stop when $\lVert g_t\rVert\le10^{-8}+10^{-6}\lVert g_0\rVert$, or at 40 outer steps. Start at zero weights. |
| Counts and history | Record each objective and gradient call, each HVP, and completed CG iterations. Save objective, gradient norm, accepted step size, work counts, and elapsed time at initialization and after accepted steps. |

## 4. Numerical verification

Describe central differences with step $\varepsilon=10^{-5}$. Use the scalar comparison between $g^\top v$ and $[E(w+\varepsilon v)-E(w-\varepsilon v)]/(2\varepsilon)$ for the two binary gradients. The softmax check uses the same formula in each coordinate of $W$. For an HVP compare with the difference of the gradients at the two perturbed parameters divided by $2\varepsilon$.

Use these **measured differences** from the existing test cases. The metric is absolute error for a single directional derivative and maximum absolute entry error for an array.

| Model | Gradient or directional derivative error | HVP error |
| --- | ---: | ---: |
| Sigmoid | $9.29\times10^{-12}$ | $1.06\times10^{-11}$ |
| Arctan | $1.51\times10^{-11}$ | $6.87\times10^{-12}$ |
| Softmax | $1.52\times10^{-10}$ | $9.71\times10^{-11}$ |

On the softmax gauge test case, the maximum absolute projected row sum was $1.11\times10^{-16}$, and the largest probability change after projection was $2.22\times10^{-16}$. Explain that these residuals are consistent with floating-point rounding for this case. The unit suite passed 27 tests. It also includes checks for bias regularization and softmax numerical stability. The optimizer-specific unit tests exercise optimizer.py. The laptop benchmark exercises newton_cg.py.

## 5. Experiments and results

Use your **laptop dataset**, with 14 configurations and five timed fits per configuration after one warm-up. The standard models compare project Newton–CG, scikit-learn Newton–CG, and scikit-learn SAGA. The custom binary model uses project Newton–CG.

- Explain objective matching. With unit example weights, scikit-learn uses mean loss and a feature penalty $\lVert W_{\mathrm{features}}\rVert_F^2/(2NC_{\mathrm{sk}})$ for the multiclass L2 model, with the squared Euclidean norm for binary. Multiply the library objective by $N$ and match coefficients to get $C_{\mathrm{sk}}=1/\lambda$. Both use the same scaled features. Scikit-learn fits its own intercept, so the passed feature matrix excludes the ones column.
- For multiclass evaluation, transpose the library coefficients to put classes in columns, append the intercept row, and project into the centered gauge. Evaluate every fit under the same project objective and gradient convention for that model.
- Bring in the **two tables** from the §6.3 results file. One gives final training objective, final gradient norm, test log loss for standard models, accuracy, and median time. The other gives Newton steps or SAGA epochs, CG iterations, HVPs, and evaluation counts where available. Copy the Windows environment and solver settings into the experiment methods.
- Bring in the **three convergence figures** against iterations, HVP count, and elapsed time from the companion PDF. The y-axis is the training gradient norm, projected for softmax. Project traces show the iterates from the median-time repeat. Scikit-learn supplies final markers. Its Newton–CG HVP count is unavailable, and SAGA performs zero HVPs while doing first-order work.
- A concrete result to discuss is ten-class Digits. All three reached **350/360 correct**, with final training objectives within $1.6\times10^{-5}$. Median times were **72.69 ms** for project Newton–CG, **49.03 ms** for scikit-learn Newton–CG, and **39.16 s** for SAGA. Describe the measured hardware, settings, and stopping criteria when drawing a comparison.

Use the saved files COT5615_6_3_benchmark_results.md for the tables and COT5615_6_3_convergence_plots.pdf for the figures.

## 6. Arctan vs. sigmoid discussion

Build this discussion around three questions. Use the evidence below from the median-time laptop fits.

### Did predictions improve?

| Dataset | Sigmoid correct | Arctan correct | Sigmoid Brier score | Arctan Brier score | Sigmoid five-bin ECE | Arctan five-bin ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Digits 0 vs. 1 | 72/72 | 72/72 | 0.000806 | 0.000179 | 0.00861 | 0.01093 |
| Breast Cancer | 112/114 | 111/114 | 0.021565 | 0.022516 | 0.03209 | 0.01846 |

Explain that Brier score is the mean squared error $(p_n-y_n)^2$ of the predicted probability of label 1. It reflects overall probability quality. For the calibration check, group probabilities into five equal-width bins from 0 to 1. Compute the absolute difference between mean predicted probability and observed positive fraction in each occupied bin and weight by its sample fraction. That gives the five-bin expected calibration error (ECE).

On Digits, arctan has the lower Brier score, and sigmoid has the lower five-bin ECE. On Breast Cancer, sigmoid has one more correct prediction and the lower Brier score, and arctan has the lower ECE. Explain the limits of these descriptive results. They come from one split with 72 or 114 test examples, and some intermediate probability bins contain only one to three examples.

### What changed in the curvature and solver work?

| Dataset | Sigmoid curvature percentiles (10th, 50th, 90th) | Arctan curvature percentiles (10th, 50th, 90th) | Sigmoid Newton steps / CG iterations / HVPs | Arctan Newton steps / CG iterations / HVPs |
| --- | --- | --- | ---: | ---: |
| Digits 0 vs. 1 | $1.95\times10^{-4}$, $1.05\times10^{-3}$, $7.31\times10^{-3}$ | $1.50\times10^{-4}$, $2.47\times10^{-4}$, $6.12\times10^{-4}$ | 8 / 82 / 82 | 8 / 69 / 69 |
| Breast Cancer | $5.63\times10^{-7}$, $1.00\times10^{-3}$, $7.72\times10^{-2}$ | $1.42\times10^{-4}$, $5.78\times10^{-4}$, $5.40\times10^{-3}$ | 8 / 110 / 110 | 9 / 100 / 100 |

Connect the arctan derivative $1/[\pi(1+u^2)]$ and the sigmoid derivative $z(1-z)$ to the diagonal factors inside $X^\top D(Xv)$. At a fixed large absolute score, the arctan derivative decays polynomially and the sigmoid derivative decays exponentially. The fitted models produce different score distributions, so use the measured percentiles when describing the fitted curvature. On Breast Cancer, arctan had a higher 10th percentile and a lower 90th percentile.

### What conclusion do the runs support?

Arctan used fewer CG iterations and HVPs on both datasets. It took the same number of outer Newton steps on Digits and one additional step on Breast Cancer. Explain that CG work depends on the spectrum of the whole regularized Hessian, which includes the data and the bias mask as well as the score derivatives. Report the work counts as an observed result from these fits. Use the actual accuracy and calibration results above to state where the activation helped and where it involved a tradeoff.

## 7. Reproduction note

State where to run the commands and what each generates. From the project root, with benchmark.py in Code/:

~~~bash
python -m pip install -r Code/requirements.txt
python -m unittest discover -s Code
python Code/main.py
python Code/benchmark.py
~~~

The benchmark writes benchmark_results.json. A named output path is available via the benchmark’s output argument. Include the experiment settings and package versions from the laptop benchmark so the reader can reproduce the setup. In the final report, place the measured tables and plots alongside the discussion they support.
