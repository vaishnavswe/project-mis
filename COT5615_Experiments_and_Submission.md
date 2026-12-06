# COT5615 experiments and submission

This run plan follows §6–8 of the revised course writeup. It uses the proposed Breast Cancer Wisconsin and Wine datasets, SAGA as the first-order reference, and the three-model scope from Lecture 34. The numerical settings below are suggested team choices. Record the settings actually used.

The §6.2 solver comparisons are complete for binary sigmoid and multiclass softmax. Sections 6–8 record the measured results. The repeated timings and convergence plots for §6.3 are still open.

## 1. Run matrix

| Dataset and task | Models and methods | Fits before repeats |
| --- | --- | ---: |
| Digits, 0 vs. 1 | Standard sigmoid with own Newton–CG, SAGA and scikit-learn Newton–CG. Custom binary with own Newton–CG. | 4 |
| Breast Cancer Wisconsin, binary | Same four fits. Record which encoded label is the positive class. | 4 |
| Digits, all ten classes | Standard multinomial softmax with own Newton–CG, SAGA and scikit-learn Newton–CG. | 3 |
| Wine, three classes | Same three softmax fits. | 3 |
| **Total** | **Four tasks, three underlying datasets, one regularization setting** | **14** |

Use the same splits for all methods within each task. The current runs use an 80/20 stratified split, seed 42, float64 and $\lambda=1$. Fix stochastic solver seeds. Fit the feature means and scales on the training partition and reuse them on the held-out partition. Record class counts per split, class order, sample sizes and the number of columns before and after adding the bias. With all original features retained, these dimensions are $64\to65$ for Digits, $30\to31$ for Breast Cancer, and $13\to14$ for Wine.

## 2. Make the reference comparison fair

The project uses a **sum** of per-example losses, unit sample weights and an unpenalized intercept. Write its objective as
$$
E=\sum_{i=1}^N\ell_i+\frac{\lambda}{2}\|w_{\rm feature}\|^2 .
$$
For unweighted L2 logistic regression, the corresponding scikit-learn reference objective can be written as $C\sum_i\ell_i+\|w_{\rm feature}\|^2/2$. Dividing by $C>0$ leaves the minimizer unchanged and gives $\lambda=1/C$. Thus if $\lambda=0.1$, use $C=10$. If you actually implement a **mean loss** with penalty $\lambda_{\rm mean}\|w_{\rm feature}\|^2/2$, multiplying by $N$ gives $C=1/(N\lambda_{\rm mean})$. Use the summed convention for the tables. The same conversion applies with Frobenius norm for the full multiclass model.

- Feed scikit-learn the standardized features before adding the ones column. Enable its own intercept and L2 regularization. Feed your solver the augmented features. Match label order, avoid sample and class reweighting, and fit the joint multinomial model on multiclass tasks.
- Evaluate both sets of fitted parameters using **your common objective and gradient evaluator**. For the standard binary case, the reference score should give the probability of the same positive class. For multiclass, transpose coefficients into the project layout, append intercepts, and align class order. A common bias shift changes no probabilities.
- At convergence, compare objective differences, gradient norms and held-out probabilities. A discrepancy warrants checking sum versus mean, intercept handling, label order, stopping tolerances and multiclass parameterization before interpreting a timing difference.
- Use one of SAG or SAGA. §6.2 also requires `newton-cg`. L-BFGS is the extra baseline mentioned indirectly in §1. Mark it separately if included. Record the installed scikit-learn version and fitted settings.

## 3. What to measure

| Output | How to collect it |
| --- | --- |
| Final training objective and gradient norm | Re-evaluate at returned weights using the same model-specific objective. Report Euclidean norm for vectors and Frobenius norm for matrices. Use the projected gradient for the centered softmax solve and label it. |
| Standard-model log loss | Report the mean held-out negative log probability of the true class, separately from the summed penalized training objective. Compute from logits with stable formulas. State the split and units. |
| Outer iterations and inner work | Count accepted Newton steps, total completed CG iterations, and all HVP evaluations. Label a SAGA iteration using its own reported unit, such as an epoch. |
| Objective and gradient evaluations | Count calls inside your solver. State how diagnostics, backtracks and final checks enter the total. Keep offline comparison measurements separate. |
| Wall-clock time | Use the same machine, thread settings and data. Time comparable fit intervals, with data loading and plotting outside. A practical choice is a warm-up followed by five repeated fits per configuration. Report the median, repeat count and exit status. |
| Histories | At initialization and each accepted step, save objective, gradient norm, cumulative counts and elapsed time. Preserve raw traces for plotting. |

**Baseline visibility.** SAGA has no inner CG solve or Hessian products. Mark CG as inapplicable and HVP work as zero by design. If a library Newton fit hides inner work, label it *unavailable* unless you measured it. Keep unavailable values distinct from measured zeros. Instrumented reference traces should identify the library version, observation points and added overhead. If you only have final library values, show genuine endpoints and say which traces are missing. Confirm with the instructor how to satisfy §6.3 for inaccessible traces. Repeated cold starts at different iteration caps are separate fits and should be labeled accordingly.

**Table layout.** Use one row per task, model and solver. A compact main table can hold training objective, final gradient norm, held-out log loss, median seconds and convergence status. A companion table keyed to the same rows can hold iterations, total CG iterations, HVPs and objective/gradient evaluations. Fill both with measured results.

## 4. Figures and interpretation

1. **Convergence against iterations.** For each task and standard model, plot a common quantity such as training gradient norm against the solver’s iteration count. Label each solver’s unit. Provide separate panels for different objectives.
2. **Convergence against HVPs.** Use cumulative HVP calls on the horizontal axis for methods that consume them. Identify first-order methods in the caption. State any unavailable trace explicitly.
3. **Convergence against time.** Use elapsed training time at each observation. Identify the timing run used for a trace, for example the run closest to the median.
4. **Calibration of the binary activations.** On the same held-out rows, group predictions by probability and compare each group’s mean prediction with its observed fraction of positive labels. Show bin counts, especially for the small Digits subset. A Brier score, the mean of $(z_i-y_i)^2$, is a simple numerical companion.
5. **Curvature and work.** Compare the observed distribution of $a'(u_i)$ for the two binary models with CG iterations per accepted Newton step, line-search backtracks and final gradient norms. Explain which runs support a claim and which do not. Custom and sigmoid training losses have different formulas and may have different additive constants. Use common held-out prediction metrics to discuss comparative performance.

## 5. Submission checklist

- [ ] Mathematical report derives all three objectives, gradients, HVPs and convexity. It states the custom activation’s domain, derivative and primitive, the bias convention and the softmax gauge.
- [x] Primary implementation contains stable activations and losses, matrix-free binary and multiclass Newton–CG, gauge projection, Armijo, stopping criteria, safeguards and evaluation counters.
- [ ] Numerical verification includes measured gradient/HVP checks and a multiclass gauge check. Any solver failure or cap is visible in the results.
- [ ] Script or notebook reproduces the splits, preprocessing, fits, timing repeats, tables and convergence plots from documented commands. Record package versions, seeds, hardware, thread settings, $\lambda$, $C$, tolerances and iteration caps.
- [ ] Data summary includes class counts and feature dimensions. Standard solvers use matched objectives. Measurements and calibration discussion reference the actual runs.
- [ ] Report includes the custom activation’s effect on curvature, CG work, convergence and held-out predictions. Label suggested choices, approximations and limits of the measurements.
- [ ] Check the Canvas assignment for exact upload format, team submission instructions and deadline. Lecture 32 announced **December 11 at 4 a.m.** and a voluntary presentation. The attached writeup does not specify packaging.

For the rubric and unresolved course details, see [Project Requirements](COT5615_Project_Requirements.md). For the algorithms behind the measurements, see [Implementation Plan](COT5615_Implementation_Plan%282%29.md).


---
## 6. Preliminary results — Digits 0 vs. 1

Both binary models used the same stratified 80/20 split (seed 42),
with 288 training images (142 zeros and 146 ones) and 72 held-out images
(36 of each label). Each row has 64 scaled pixel values and a final 1 for the
bias. We trained both models with our Newton–CG solver and Armijo
backtracking, starting from zero weights with $\lambda=1$.

| Metric | Sigmoid | Arctan |
| --- | ---: | ---: |
| Solver status | Converged | Converged |
| Accepted Newton steps | 8 | 8 |
| Initial training objective | 199.626388 | 0.000000 |
| Final training objective | 2.930779 | −368.313711 |
| Final gradient norm | 2.333e-4 | 1.544e-4 |
| Objective evaluations | 9 | 9 |
| Gradient evaluations | 9 | 9 |
| Hessian–vector products | 82 | 69 |
| Completed CG iterations | 82 | 69 |
| Held-out accuracy | 72/72 (100%) | 72/72 (100%) |

On this split, both models took eight Newton steps and classified all
72 held-out images correctly. Arctan used 13 fewer Hessian–vector products.
Each objective decreased relative to its own starting value. The models
use different loss functions and objective baselines.

These results used NumPy 2.3.5 and scikit-learn 1.8.0. To reproduce both runs from `Code/`, use:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python main.py
```

### Standard sigmoid solver comparison (§6.2)

The project Newton–CG, scikit-learn Newton–CG, and SAGA use the same Digits
0 vs. 1 split and scaled pixels. All three are evaluated using the objective
and gradient from Lecture 30, slides 7–8. Each score is $u_n=w^T x_n$,
where $x_n$ ends in a 1 and $w$ ends in the bias. The training objective is

$$
E_{LR}(w) =
\sum_{n=1}^{N}\bigl[\log(1+e^{u_n})-y_n u_n\bigr]
+\frac{\lambda}{2}\lVert w_{\mathrm{features}}\rVert_2^2.
$$

For unweighted samples, scikit-learn divides the sum of the losses by $N$
and adds $\lVert w_{\mathrm{features}}\rVert_2^2/(2NC)$. Multiplying its
objective by $N$ gives the same sum of losses with a penalty coefficient
of $1/(2C)$. Matching the coefficients gives $C=1/\lambda$. Scikit-learn
fits the intercept separately and leaves it out of the penalty. We give
it the 64 scaled pixel columns and put its fitted intercept back at the
end of $w$ for evaluation. See [scikit-learn's binary logistic regression objective](https://scikit-learn.org/1.8/modules/linear_model.html#binary-case).

The run above prints this comparison for $\lambda=1$ and $C=1$. The two
scikit-learn fits used a tolerance of $10^{-8}$ and at most 20,000 solver
iterations. SAGA used seed 42. Test log loss is the mean of the same
per-example logistic losses over the 72 test images.

| Solver | Training objective | Final gradient norm | Test log loss | Test accuracy |
| --- | ---: | ---: | ---: | ---: |
| Project Newton–CG | 2.930779113 | 2.333e-4 | 0.009067199 | 72/72 (100%) |
| scikit-learn Newton–CG | 2.930779109 | 6.038e-7 | 0.009066640 | 72/72 (100%) |
| scikit-learn SAGA | 2.930779109 | 8.666e-6 | 0.009066662 | 72/72 (100%) |

## 7. Preliminary results — Breast Cancer Wisconsin

The standard sigmoid comparison uses the same solver settings, $\lambda=1$
and $C=1$, and the same Lecture 30 equations as the Digits comparison.
The stratified 80/20 split (seed 42) has 455 training examples and 114
test examples. The class counts for labels 0 and 1 are 170 and 285 in
training, and 42 and 72 in testing. After scaling, each row has 30 feature
entries and a final 1 for the bias.

| Solver | Training objective | Final gradient norm | Test log loss | Test accuracy |
| --- | ---: | ---: | ---: | ---: |
| Project Newton–CG | 29.797696318 | 1.920e-5 | 0.077872035 | 112/114 (98.25%) |
| scikit-learn Newton–CG | 29.797696318 | 9.989e-7 | 0.077872011 | 112/114 (98.25%) |
| scikit-learn SAGA | 29.797696318 | 6.392e-6 | 0.077872000 | 112/114 (98.25%) |

### Project Newton–CG on both binary activations

Both models used the same Breast Cancer split, started at zero weights,
and used $\lambda=1$.

| Metric | Sigmoid | Arctan |
| --- | ---: | ---: |
| Solver status | Converged | Converged |
| Accepted Newton steps | 8 | 9 |
| Initial training objective | 315.381967 | 0.000000 |
| Final training objective | 29.797696 | −492.929469 |
| Final gradient norm | 1.920e-5 | 2.815e-7 |
| Objective evaluations | 9 | 10 |
| Gradient evaluations | 9 | 10 |
| Hessian–vector products | 110 | 99 |
| Completed CG iterations | 110 | 99 |
| Held-out accuracy | 112/114 (98.25%) | 111/114 (97.37%) |

Arctan used 11 fewer Hessian–vector products and took one more accepted
Newton step. Sigmoid classified one more test example correctly. Each
training objective uses its own loss and starting value.

The same command from `Code/` prints both sigmoid comparison tables and the
Newton–CG results for arctan.

## 8. Standard softmax solver comparison (§6.2)

All three solvers use the same stratified 80/20 splits (seed 42), training
means and scales, and float64 features. Counts below are in class label order.

| Dataset | Training class counts | Test class counts | Feature columns → augmented columns |
| --- | --- | --- | ---: |
| Digits (classes 0–9) | 142, 146, 142, 146, 145, 145, 145, 143, 139, 144 | 36, 36, 35, 37, 36, 37, 36, 36, 35, 36 | 64 → 65 |
| Wine (classes 0–2) | 47, 57, 38 | 12, 14, 10 | 13 → 14 |

All comparisons use Lecture 34's summed softmax objective with the
$\lambda/2$ squared Frobenius penalty on the feature weights. The
unweighted scikit-learn objective uses the mean loss and a penalty of
$\lVert W_{\mathrm{features}}\rVert_F^2/(2NC)$. Multiplying by $N$ gives
the project objective when $C=1/\lambda$. Scikit-learn fits its own intercept
on the scaled features. To evaluate each fit using the project equations, we
transpose its coefficients to put classes in columns, put the intercepts
in the last row, and center each row across classes to enforce $We=0$.
We report the Frobenius norm of the projected gradient and average the
unregularized softmax loss over the held-out examples. [Lecture 34, slides 2–5 and 8–9](Lecture%20slides/Logistic%20Regression/cot5615fa26_lecture34_MC-LR_code.pdf) [scikit-learn's multinomial objective](https://scikit-learn.org/1.8/modules/linear_model.html#multinomial-case)

The recorded run used $\lambda=1$, $C=1$, NumPy 2.3.5, and scikit-learn 1.8.0.
The scikit-learn tolerance was $10^{-8}$ for Newton–CG and $10^{-7}$ for
SAGA, with a 20,000-iteration cap and seed 42. At $10^{-8}$, SAGA reached
the cap on Digits. Both softmax comparisons below ran without convergence
warnings at the recorded settings. Our Newton–CG used zero initial weights,
a cap of 40 outer steps and 100 CG iterations per step, CG residual tolerance
$10^{-3}$ relative to the right-hand side, and gradient threshold
$10^{-8}+10^{-6}\lVert G_0\rVert_F$, where $G_0$ is the initial projected gradient.

| Dataset | Solver | Training objective | Final projected gradient norm | Test log loss | Test accuracy |
| --- | --- | ---: | ---: | ---: | ---: |
| Digits (ten classes) | Project Newton–CG | 95.505273892 | 5.641e-05 | 0.102908364 | 350/360 (97.22%) |
| Digits (ten classes) | scikit-learn Newton–CG | 95.505273892 | 6.797e-08 | 0.102909504 | 350/360 (97.22%) |
| Digits (ten classes) | scikit-learn SAGA | 95.505289746 | 3.208e-03 | 0.102895440 | 350/360 (97.22%) |
| Wine | Project Newton–CG | 10.096344183 | 4.012e-05 | 0.073890492 | 35/36 (97.22%) |
| Wine | scikit-learn Newton–CG | 10.096344182 | 3.014e-07 | 0.073890356 | 35/36 (97.22%) |
| Wine | scikit-learn SAGA | 10.096344182 | 1.795e-05 | 0.073890228 | 35/36 (97.22%) |

The maximum difference between the three training objectives was
$1.59\times10^{-5}$ on Digits, and the Wine objectives agreed to eight decimal places. On Digits, SAGA
stopped with a larger gradient norm than either Newton–CG solver. Our
Newton–CG took 8 outer steps and 338 Hessian–vector products on Digits,
and 7 outer steps and 79 Hessian–vector products on Wine. The largest
absolute row sum of the returned $W$ was $7.77\times10^{-16}$ on Digits
and $1.11\times10^{-16}$ on Wine.

We also checked $\lambda=2$ with $C=0.5$. The objective spreads were
$5.28\times10^{-6}$ on Digits and $1.03\times10^{-10}$ on Wine.
Across the four scikit-learn fits at that setting, the converted weights
reproduced scikit-learn's held-out probabilities within $1.5\times10^{-15}$
and log loss within $5\times10^{-17}$. All 27 unit tests passed.

From the repository root, reproduce the standard-model tables and run the tests.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -W error Code/main.py
python -m unittest discover -s Code
```
