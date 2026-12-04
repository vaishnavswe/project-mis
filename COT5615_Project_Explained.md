# COT5615 project explained

**Start with one handwritten digit.** Imagine the image shows a 1. Your program sees 64 pixel values and the training label $y=1$. At first it may give “1” a probability of only 0.5. The project is about how to change the weights, how to check that each change helped, and what happens when you change the rule that turns a score into a prediction.

## Follow one example through training

1. **Make a score.** Each pixel has a weight. Multiply pixels by their weights, add the results, then add a bias $b$. The resulting number $u$ can be positive or negative. Adding a final feature equal to one lets you include $b$ in the same dot product.
2. **Turn the score into a prediction.** For the standard binary model, the sigmoid gives $z=1/(1+e^{-u})$. At $u=0$, both outcomes have probability 0.5. At $u=2$, the probability of class 1 is about 0.881.
3. **Measure the error.** If the true label is 1, the logistic loss is $-\log z$. Moving from $u=0$ to $u=2$ lowers it from about 0.693 to 0.127. If that image had label 0, the same change would *raise* the loss to about 2.127. The training objective adds these losses over all images plus a penalty for large feature weights.
4. **Find a direction that improves the total.** For one image the derivative with respect to its score is $z-y$. At the beginning our example gives $0.5-1=-0.5$. A small increase in its score would help. Other images vote through their own residuals and features. Adding those contributions and the penalty derivative gives the **gradient**.
5. **Choose how far to move.** Newton’s method also uses curvature to propose a change in the weights. Armijo tests that change on the actual training objective. If the full step fails to give sufficient improvement, try a shorter step along the same direction.

The positive-class prediction, the example’s loss and the total training objective are three different numbers. When timing solvers, compare the **same total objective**. When checking predictions on held-out data, evaluate the probabilities. [Lectures 28](https://chatgpt.com/library?file_id=libfile_b4ecbd3f9a8881918e66c1a1871d4976&account_id=personal) [and 29](https://chatgpt.com/library?file_id=libfile_a400a034baac81919d3737d6979d1eac&account_id=personal)

## Why the course spent time on linear systems

At the current weights, Newton approximates the loss surface by a quadratic. Its minimum solves $Hd=-g$. Here $g$ is the gradient, $H$ describes curvature, and $d$ is the proposed change. For a large model, writing down every entry of $H$ is expensive. Conjugate gradient (CG) can solve approximately using a function that answers a smaller question: **given a trial direction $v$, how does the gradient change along it?** The answer is $Hv$.

The binary case makes this concrete. Imagine one standardized feature plus a bias. For two examples, take rows $(0,1)$ and $(2,1)$. At zero weights each sigmoid prediction is 0.5, so each curvature is $0.5(1-0.5)=0.25$. For trial direction $v=(1,1)$:

| Operation | Result | Meaning |
| --- | --- | --- |
| Multiply $Xv$ | $(1,3)$ | Changes in the two example scores |
| Multiply each by its curvature | $(0.25,0.75)$ | Changes in predicted probabilities to first order |
| Multiply by $X^\top$ | $(1.5,1)$ | Combined change in the feature and bias gradients |
| Add the penalty contribution for $\lambda=0.1$ | $(1.6,1)$ | Full HVP, with the bias excluded from the penalty |

The solver can ask this question several times at the same weights. Those are **inner CG iterations**. Once Armijo accepts a weight update, you have taken one **outer Newton iteration**. The distinction matters when two solvers reach the same answer after different amounts of computation.

## What changes in each classifier?

| Model | What one example produces | What you learn from it |
| --- | --- | --- |
| Standard binary | One score and one sigmoid probability | Establish that the implementation reaches the same solution as established solvers on the same objective. |
| Custom binary | One score and a probability from a different increasing curve | Changing the curve changes both the loss and its curvature. Measure what this does to predictions, calibration and CG work. |
| Standard multiclass | One score per class, normalized together by softmax | Increasing one class score affects every class probability. Your multiclass HVP must account for that interaction. |

**Why a custom activation needs a matching loss.** Say the new probability is $a(u)$. Lecture 32 gives a way to build a loss whose derivative is exactly $a(u)-y$. Take an antiderivative $F$ of $a$ and use $F(u)-yu$. Differentiating once gives the residual. Differentiating again gives $a'(u)$. An increasing activation yields nonnegative curvature, so you can use the same Newton–CG algorithm. The derivations guide connects this construction to the Bregman divergence and Legendre conjugate. [Lecture 32](https://chatgpt.com/library?file_id=libfile_d8e20aab2c14819194f04fa26cbd597c&account_id=personal)

**Why softmax needs a gauge.** Scores $(2,1,0)$ and $(12,11,10)$ have identical class probabilities. Adding the same number to every score multiplies every exponential by the same factor, which cancels. Subtracting the largest score for each image makes exponentiation stable. Centering the model weights across classes fixes a shared direction during the Newton solve. Both use the same identity and occur at different points in the code. [Lecture 34, pp. 8–12](https://chatgpt.com/library?file_id=libfile_bbe23b672cb48191a606adaecc9ce682&account_id=personal)

## What a successful project shows

First, convince the reader that the math and code agree. For example, compare an HVP to the measured change in the gradient after a tiny weight perturbation. Next, show whether your standard models reach comparable objectives and predictions to the reference solvers and how much work each took. Finally, compare the two binary activations on the same examples. If both predict the same digit but one says 0.70 and the other says 0.95, accuracy alone misses a potentially important difference. A calibration plot asks how often examples given a particular probability actually belong to class 1.

For the equations behind these steps, read [Math Derivations](COT5615_Math_Derivations.md). For the first runnable milestone, see [Implementation Plan](COT5615_Implementation_Plan.md).
