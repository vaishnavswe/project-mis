# Convex Classification Beyond Softmax

COT 5615 · Mathematics for Intelligent Systems · Fall 2026

This project uses matrix-free Newton–conjugate gradient (Newton–CG) to train three classifiers: binary logistic regression with sigmoid, binary classification with a custom activation, and multiclass logistic regression with softmax.

Start with [Project Explained](COT5615_Project_Explained.md) for an overview or the [Implementation Plan](COT5615_Implementation_Plan.md) 


dont fully trust any of the MD files  or follow them at face value, its ai generated so, it might have mistakes. especially the maths_derivations.md does not use the same notation as what we know. 
## Setup

From the project folder, install NumPy and scikit-learn using [requirements.txt](requirements.txt).

```bash
python -m pip install -r requirements.txt
```

The Digits dataset comes with scikit-learn, so the experiment loads it directly.

## Files

| File | What it covers |
| --- | --- |
| [COT5615_Project_Requirements.md](COT5615_Project_Requirements.md) | Project scope, what to implement by hand, permitted library use, deliverables, and the grading rubric. |
| [COT5615_Project_Explained.md](COT5615_Project_Explained.md) | A plain-language walkthrough of how the models make predictions and how Newton–CG trains them. |
| [COT5615_Math_Derivations.md](COT5615_Math_Derivations.md) | Objectives, gradients, Hessian–vector products, convexity proofs, the softmax gauge, and a worked example of a custom binary activation. |
| [COT5615_Implementation_Plan.md](COT5615_Implementation_Plan.md) | Build order, starting with Digits 0 vs. 1, plus pseudocode and numerical checks for the solvers. |
| [COT5615_Experiments_and_Submission.md](COT5615_Experiments_and_Submission.md) | Datasets, scikit-learn comparisons, evaluation metrics, plots, and the submission checklist. |

## Updates



### December 4, 2026

- Created the five project guides and this README.
- Recorded the project scope after Lecture 34. The custom activation applies to binary classification. The multiclass model uses standard softmax.
- Prepared the Digits data for telling handwritten 0s and 1s apart. The script splits the data into training and test sets, scales the pixels using training statistics, and adds a column of ones for the bias.
- Implemented the standard sigmoid model from §3.1 of the writeup. It can compute predictions, loss, the gradient, and the Hessian–vector product needed for training.
- Finished the checks in Section 2 of the implementation plan. The zero-weight results matched what we expected, the bias stayed out of the penalty, and the code handled large scores without overflow.

### Next milestone

Train the 0-vs-1 model with Newton–CG and compare the result with scikit-learn.

Add new dated entries at the top of **Updates** as work lands. Include what changed and link to the relevant files when available.
