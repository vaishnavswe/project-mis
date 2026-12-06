# COT5615 project requirements

**Convex Classification Beyond Softmax · Fall 2026.** Your team is responsible for three classifiers, one matrix-free Newton–CG solver, and experiments showing how the solver and the choice of activation behave. Use the revised course writeup whose §4.1 is followed immediately by §5. The copy used here is `cot5615fa26_project_desiderata-1-1(2).pdf`. Its title page still says *Draft 0.1*.

## What to build

| Classifier | Where to run it | What your team supplies |
| --- | --- | --- |
| Binary sigmoid logistic regression | Digits 0 vs. 1 and a second binary task | Stable sigmoid and softplus, regularized objective, analytic gradient and Hessian–vector product (HVP). Lecture 30 supplies a binary template you can adapt. |
| Binary classifier with a nonstandard activation | The same two binary tasks | Choose a differentiable increasing map into $(0,1)$. Derive its matching loss and curvature, implement them, and discuss what changes relative to sigmoid. |
| Multiclass softmax regression | All ten Digits classes and a second multiclass task | Write the multiclass implementation, including stable log-sum-exp, gradient, matrix-free HVP and the softmax gauge. Lecture 34 supplies selected code examples. |

The overview still mentions a custom multiclass activation. Lecture 34 explicitly removes it and limits the team-designed activation to binary classification. The detailed multiclass section in this copy ends at standard softmax (§4.1). [Lecture 34 slides](Lecture%20slides/Logistic%20Regression/cot5615fa26_lecture34_MC-LR_code.pdf)

## What “write it by hand” means here

- **Your primary implementation** should expose the model math and the training algorithm. A self-contained approach is to write the loss, gradient, HVP, Newton loop, inner CG, Armijo search and multiclass gauge yourselves. The writeup explicitly allows optimization libraries for verification. Implementing inner CG yourselves is the conservative reading of “self-contained.”
- **NumPy arithmetic is consistent with the lectures.** The instructor uses matrix multiplication, sums, exponentials and `np.logaddexp`. For example, the binary HVP applies `X.T @ (curvature * (X @ v))` and then adds the masked regularization term. Those operations are the implementation of the formula. [Lecture 30, pp. 7–10](Lecture%20slides/Logistic%20Regression/cot5615fa26_lecture30_Logistic_Regression_Code.pdf)
- **Use scikit-learn for reference fits.** For standard sigmoid and softmax, §6.2 lists your Newton–CG, scikit-learn SAG **or** SAGA, and scikit-learn `newton-cg`. Document how their objectives and regularization strengths match. The custom activation runs through your solver.

## Requirements shared by all runs

- Fit feature scaling on training data only. Add a bias coordinate equal to one after scaling. Apply the $\lambda/2$ squared-weight penalty only to feature weights.
- At each Newton step solve $H d=-g$ approximately using only HVPs. Use Armijo backtracking on the full regularized objective. Include inner and outer stopping rules, a maximum inner iteration count and a documented safeguard.
- Count objective, gradient and HVP evaluations. Record total inner CG iterations separately from outer iterations.
- Use at least **three underlying datasets**. Digits 0 vs. 1 and ten-class Digits are both required and constitute one dataset. The writeup proposes Breast Cancer Wisconsin and Wine to complete the design. Report class counts and postprocessing feature dimensions.
- Provide the training objective, final gradient norm, standard-model log loss, work counts and median wall-clock time. Plot convergence against iterations, cumulative HVPs and time. Discuss the custom activation’s calibration and the effect of its derivative on optimization.

## What gets graded

| Provisional weight | Evidence to include |
| --- | --- |
| 25% · Derivations and convexity | Derive each objective, gradient and HVP. Show why each curvature is nonnegative. |
| 25% · Newton–CG and HVPs | Self-contained binary and multiclass fits, working matrix-free operators, gauge and line search. |
| 15% · Numerical verification and software quality | Evidence that the derivatives, gauge and solver work, with enough detail to reproduce the checks. |
| 20% · Experiments and solver comparisons | Matched objectives on the required tasks, measured work, timing and convergence. |
| 15% · Interpretation, writing and reproducibility | Explain results, calibration and solver behavior. Provide runnable experiments and settings. |

The five guides are planning and study materials. The course deliverables include your mathematical report, implementation, reproducible experiment script or notebook, measured tables and plots, and interpretation of your results.

## Items worth confirming

| Question | Working decision |
| --- | --- |
| Does the supplied arctan example satisfy “design your own”? | The implementation uses the arctan example given in §3.2. The math guide explains its curvature and why its loss uses an integral starting at zero. |
| Is a quasi-Newton baseline required? | §1 mentions one, while §6.2 lists SAG/SAGA and Newton–CG. Complete the listed comparisons first. An L-BFGS comparison would cover the additional wording if requested. |
| How should library-solver traces or hidden counters be reported? | Record observable quantities and document the instrumentation. Ask which substitute the instructor accepts where a required trace is unavailable. |
| What does Canvas require at upload? | Lecture 32 announced **Friday, December 11 at 4 a.m.** and described the presentation as voluntary. Check the posted assignment for the controlling deadline, submission format and presentation instructions. |

Start with [Project Explained](COT5615_Project_Explained.md) for the intuition or [Implementation Plan](COT5615_Implementation_Plan%282%29.md) for the code and verification steps.
