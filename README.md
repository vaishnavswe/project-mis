# Convex Classification Beyond Softmax

COT 5615 · Mathematics for Intelligent Systems · Fall 2026

This project uses matrix-free Newton–conjugate gradient (Newton–CG) to train three classifiers: binary logistic regression with sigmoid, binary classification with a custom activation, and multiclass logistic regression with softmax.

Start with [Project Explained](COT5615_Project_Explained.md) for an overview or the [Implementation Plan](COT5615_Implementation_Plan%282%29.md).

These guides were drafted with AI. Check the equations against the lecture slides and use the revised course writeup for submission requirements. Its multiclass section ends at §4.1.

## Setup

From the repository root, install the packages and run the experiments.

```bash
python -m pip install -r Code/requirements.txt
python Code/main.py
```

The script loads Digits, Breast Cancer Wisconsin, and Wine from scikit-learn. To run the tests from the repository root, use `python -m unittest discover -s Code`.

## Files

| File | What it covers |
| --- | --- |
| [COT5615_Project_Requirements.md](COT5615_Project_Requirements.md) | Project scope, what to implement by hand, permitted library use, deliverables, and the grading rubric. |
| [COT5615_Project_Explained.md](COT5615_Project_Explained.md) | A plain-language walkthrough of how the models make predictions and how Newton–CG trains them. |
| [COT5615_Math_Derivations.md](COT5615_Math_Derivations.md) | Objectives, gradients, Hessian–vector products, convexity proofs, the softmax gauge, and a worked example of a custom binary activation. |
| [Implementation plan](COT5615_Implementation_Plan%282%29.md) | Build order, starting with Digits 0 vs. 1, plus pseudocode and numerical checks for the solvers. |
| [COT5615_Experiments_and_Submission.md](COT5615_Experiments_and_Submission.md) | Datasets, scikit-learn comparisons, evaluation metrics, plots, and the submission checklist. |

The [experiment script](Code/main.py) calls the [data loaders](Code/datasets.py) and the [Newton–CG solver](Code/newton_cg.py). The [softmax code](Code/softmax.py) contains the multiclass objective, gradient and Hessian–vector product.

## Updates

### December 6, 2026

- Our solver now trains all three models. The two binary models use sigmoid and arctan. The multiclass model uses softmax.
- We compared our sigmoid solver with scikit-learn Newton–CG and SAGA. All three got 72/72 test examples right on Digits 0 vs. 1 and 112/114 on Breast Cancer. The [experiment tables](COT5615_Experiments_and_Submission.md) also show how closely their objectives agree.

- Ran the same three solvers on ten-class Digits and Wine using softmax. The experiment guide records the results, settings, and verification checks for all four standard-model comparisons.

### December 4, 2026

- Created the five project guides and this README.
- Prepared the Digits data for telling handwritten 0s and 1s apart. The script splits the data into training and test sets, scales the pixels using training statistics, and adds a column of ones for the bias.
- Implemented the standard sigmoid model from §3.1 of the writeup. It can compute predictions, loss, the gradient, and the Hessian–vector product needed for training.

### Next milestone

Collect repeated timings, summarize solver work, and make the convergence plots (§6.3).
