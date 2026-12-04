# COT5615 implementation plan

**First milestone:** train your own standard binary model on Digits 0 vs. 1, check its derivatives, then reproduce the fit with the reference Newton solver. That single run exercises data preparation, model math, Newton–CG, the line search and the objective conversion before you add multiclass shapes.

## 1. Agree on inputs and interfaces (Writeup §2 — Common setup)

Use `float64`, examples as rows, a **final bias coordinate**, and one column per class in $W$. Keep a separate view of the standardized features before adding the bias for scikit-learn. This guide uses $P=D+1$, $X$ of shape $(N,P)$ and $W$ of shape $(P,K)$. Lecture 30’s binary code puts the bias first. Lecture 34’s multiclass snippets put classes in rows. If you adapt either snippet, translate its axes and bias index together. [Lecture 30, pp. 7–10](https://chatgpt.com/library?file_id=libfile_fd88fe75e4d481918a731b282b13f902&account_id=personal) [Lecture 34, pp. 10–12](https://chatgpt.com/library?file_id=libfile_bbe23b672cb48191a606adaecc9ce682&account_id=personal)

| Routine | Input and output |
| --- | --- |
| `objective(theta)` | Returns the summed data loss plus the masked penalty as a scalar. Armijo calls this for each trial. |
| `gradient_and_state(theta)` | Returns the gradient and per-example quantities reusable at the current weights, such as binary curvature or softmax probabilities. |
| `hvp(state, direction)` | Returns one Hessian product of the same shape as the direction. Keep state fixed throughout the current CG solve. |
| `project(direction)` | For multiclass, subtract the mean across class columns from each row. For binary, return the direction directly. |
| `fit(...)` | Returns fitted weights, exit status and a history containing objective, gradient norm, work counts and elapsed time. |

Build the primary solver from the math with NumPy. The professor explicitly allows adapting the binary starter and supplies multiclass snippets as hints. Implement the multiclass training path yourself. Use library fits to benchmark or verify. [Project writeup, §5–7](https://chatgpt.com/library?file_id=libfile_64b703582d0081919b06fed5eaccde87&account_id=personal)

## 2. Make one binary task work (Writeup §3.1 — Standard sigmoid model, and §6.1 — Datasets)

1. Select Digits labels 0 and 1. Create a reproducible stratified split. Fit means and standard deviations on training features. Give a constant training column a scale of one. Apply the same transform to held-out rows, then append the ones.
2. Start at zero weights. For hard labels compute each sigmoid loss as `np.logaddexp(0, (1 - 2*y) * u)` with signed or floating labels and `u = X @ w`. For $u\ge0$, evaluate the sigmoid as $1/(1+e^{-u})$. On the negative branch use $e^u/(1+e^u)$. Index the two branches independently to avoid evaluating the unused exponential.
3. Form `g = X.T @ (z - y) + lam * masked(w)` and cache `r = z * (1 - z)`. Return `X.T @ (r * (X @ v)) + lam * masked(v)` for the product. A mask zeros the final feature entry or feature row on a copy.
4. At zero weights check $E=N\log 2$, $z_i=0.5$ and $r_i=0.25$. Perturb only the intercept and check that the penalty stays fixed. Test with scores around $-1000$ and $1000$ so unstable exponentiation shows up early.

## 3. Write the shared Newton–CG solver (Writeup §5 — Newton–CG)

**Outer loop.** Evaluate the objective at initialization. At the current weights compute the gradient and model state. Stop on a documented gradient criterion such as $\|g_t\|\le\epsilon_{\rm abs}+\epsilon_{\rm rel}\|g_0\|$. Use the Frobenius norm for matrix parameters. Also set an outer cap and record a distinct status if the cap is reached. Project the multiclass gradient before solving.

**Inner loop.** For $H d=b$ with $b=-g$, start with $d=0$, $r=b$ and $p=r$. The residual measures how far $Hd$ is from $b$. Use the sum of entrywise products as `dot` for vectors or matrices. The following order keeps the old and new residual norms distinct.

```text
rr = dot(r, r)
while sqrt(rr) > inner_rtol * norm(b) and iterations < inner_cap:
    h = hvp(state, p)
    curvature = dot(p, h)
    if curvature is nonfinite or nonpositive:
        exit CG with a curvature flag
    step = rr / curvature
    d = d + step * p
    r = r - step * h
    next_rr = dot(r, r)
    p = r + (next_rr / rr) * p
    rr = next_rr
    iterations += 1
```

For multiclass, use the projected operator $V\mapsto\Pi(H[\Pi(V)])$ and a centered right-hand side. Count every actual HVP call, even one that triggers the safeguard. If CG hits its cap, a finite accumulated direction can still be used if its slope is negative. Document the cap and the residual tolerance.

**Accept a step.** Compute $s=\langle g,d\rangle$. If the direction is nonfinite or $s\ge0$ away from convergence, try the projected negative gradient and recompute $s$. Start with $\alpha=1$. Accept a finite trial only when $E_{\rm trial}\le E_{\rm current}+c\alpha s$. Otherwise halve $\alpha$ and retry. Example choices are $c=10^{-4}$ and minimum $\alpha=10^{-12}$. If the search exhausts its budget, keep the last accepted weights and record line-search failure. Reuse the accepted objective for the next iteration, update the weights and refresh the state there. [Lecture 29](https://chatgpt.com/library?file_id=libfile_a400a034baac81919d3737d6979d1eac&account_id=personal)

**Record work as it happens.** Increment objective counts for every evaluation, including rejected and accepted trials. Count gradient and HVP calls at their evaluation points. Keep both completed CG iterations and HVP calls. Store an initial history row and one row per accepted step. Evaluate the final gradient at the returned weights even if a cap was reached. Mark any timing or evaluation performed solely for offline analysis separately.

## 4. Add multiclass softmax and its gauge (Writeup §4.1 — Standard softmax model)

Use the $P\times K$ layout consistently in the following operations. $Y$ and $Z$ both have shape $N\times K$. All sums that normalize classes operate within an example.

```text
U = X @ W
B = U - row_max(U)                         # row_max has shape (N, 1)
T = exp(B)
Z = T / row_sum(T)
loss_i = log(row_sum(T))[i, 0] - B[i, true_class[i]]
G = X.T @ (Z - Y) + lam * masked(W)

V = project(V)                            # mean across K for each feature row
A = X @ V
R = Z * (A - row_sum(Z * A))              # row_sum retains shape (N, 1)
HV = project(X.T @ R + lam * masked(V))
```

The full objective sums `loss_i` and adds $\lambda\|\mathrm{masked}(W)\|_F^2/2$. Set `project(W) = W - W.mean(axis=1, keepdims=True)`. Center the initial and accepted weights, the gradient, and the directions used by CG. The mask zeroes `W[-1, :]` on a copy. For the transposed slide layout, the corresponding class mean uses `axis=0`. Check $E(0)=N\log K$, each probability row sums to one, and each projected weight row sums to zero.

## 5. Plug in the custom binary model (Writeup §3.2 — A general monotone activation)

Keep the binary data, solver and mask. Change the functions that return $a(u)$, $a'(u)$ and the matching primitive $F(u)$. The objective uses $F(u)-yu$, the gradient uses $a(u)-y$, and the HVP uses $a'(u)$. The [Math Derivations](COT5615_Math_Derivations.md) include one candidate and the arctan caveat.

For the worked square-root candidate, let $s=(2y-1)u$ and $h=\operatorname{hypot}(1,s)$. Its hard-label loss is $(h-s)/2$. For $s>0$, evaluate it as $1/[2(h+s)]$ to avoid subtracting nearly equal numbers. For $s\le0$, the direct form is stable. Apply similar care to residuals in saturated tails. For example, $a(u)-1=-a(-u)$ and $a(-|u|)=1/[2h(h+|u|)]$. State the exact activation and normalization your team ends up using.

## 6. Verification before running the full comparison (Writeup §7, item 3 — Numerical checks, and §6.2 — Solver comparisons)

| Check | Procedure | Expected evidence |
| --- | --- | --- |
| Gradient | Compare $\langle g,v\rangle$ with $[E(\theta+h v)-E(\theta-h v)]/(2h)$ at a nonzero weight. | Agreement improves over sensible step sizes before roundoff dominates. |
| HVP | Compare $H[v]$ with $[g(\theta+h v)-g(\theta-h v)]/(2h)$. | Small relative error for several directions and all three models. |
| Gauge and symmetry | Use centered $V$ for constrained derivative checks. Compare $\langle A,H[B]\rangle$ with $\langle H[A],B\rangle$. Add a common shift to logits. | Centered products, symmetric bilinear forms and unchanged softmax probabilities. |
| Solver behavior | Inspect accepted Armijo steps, final gradient norm, CG residuals, exit status and counters. | Actual decrease meets the bound. A capped or failed run is identifiable. |
| Reference fits | Evaluate the same training objective and gradient on your weights and the reference weights. | Comparable objectives and predictions at tight tolerances. Center multiclass weights before a coefficient comparison. |

Use a small repeatable synthetic example for derivative checks. Normalize the trial direction and try $h=10^{-3},10^{-4},10^{-5},10^{-6}$ in float64. Record the observed errors. Once one binary and one multiclass reference comparison agree, run the [experiment matrix](COT5615_Experiments_and_Submission.md).
