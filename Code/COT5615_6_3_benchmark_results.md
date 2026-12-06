# §6.3 Benchmark results

The laptop completed all 70 timed fits across 14 configurations. Each configuration used one warm-up and five timed fits. The tables and figures use the run at the median fit time. The table also reports the minimum and maximum of the five timings.

Runs used Windows 11 on an Intel64 processor (family 6, model 186), Python 3.14.3, NumPy 2.4.4, SciPy 1.18.1, scikit-learn 1.9.1, and threadpoolctl 3.8.0. Each detected BLAS and OpenMP pool used one thread. Every solver used the same stratified 80/20 split within each dataset (seed 42), training-set feature scaling, and $\lambda=1$. The reference fits used $C=1/\lambda=1$. Timing covers the project optimizer call or scikit-learn's fit call. Dataset preparation and test-set evaluation took place outside the timer.

Project Newton–CG used at most 40 outer steps and 100 CG iterations per step, a relative CG residual tolerance of $10^{-3}$, and gradient stopping tolerances of $10^{-8}$ absolute and $10^{-6}$ relative to the initial norm. The reference solvers had a 20,000-iteration cap and seed 42. Their stopping tolerance was $10^{-8}$, with $10^{-7}$ for multiclass SAGA. All project fits reached their convergence criterion and the reference fits completed without warnings.

## Model results and wall-clock time

The objective is the summed training loss plus regularization. The softmax gradient column gives the Frobenius norm after projection onto the gauge subspace. Test log loss is the mean unregularized loss for the standard models. Arctan uses its own loss and objective scale.

| Dataset | Model | Solver | Training objective | Final gradient norm | Test log loss | Test accuracy | Median fit (s) | Min–max fit (s) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Digits 0 vs. 1 | Sigmoid | Project Newton–CG | 2.930779113 | 2.3330e-04 | 0.009067199 | 100.00% | 0.001734 | 0.001585–0.001842 |
| Digits 0 vs. 1 | Arctan | Project Newton–CG | -368.313711101 | 1.5445e-04 | — | 100.00% | 0.001464 | 0.001432–0.001613 |
| Digits 0 vs. 1 | Sigmoid | scikit-learn Newton–CG | 2.930779109 | 6.0382e-07 | 0.009066640 | 100.00% | 0.003234 | 0.002621–0.004456 |
| Digits 0 vs. 1 | Sigmoid | scikit-learn SAGA | 2.930779109 | 8.6661e-06 | 0.009066662 | 100.00% | 0.209660 | 0.206448–0.227055 |
| Breast Cancer | Sigmoid | Project Newton–CG | 29.797696318 | 1.9140e-05 | 0.077872035 | 98.25% | 0.002164 | 0.002091–0.002333 |
| Breast Cancer | Arctan | Project Newton–CG | -492.929468943 | 2.8062e-07 | — | 97.37% | 0.002090 | 0.001906–0.002255 |
| Breast Cancer | Sigmoid | scikit-learn Newton–CG | 29.797696318 | 9.9916e-07 | 0.077872011 | 98.25% | 0.003430 | 0.002901–0.003911 |
| Breast Cancer | Sigmoid | scikit-learn SAGA | 29.797696318 | 6.3915e-06 | 0.077872000 | 98.25% | 0.152831 | 0.150335–0.153839 |
| Digits (10 classes) | Softmax | Project Newton–CG | 95.505273892 | 5.6608e-05 | 0.102908360 | 97.22% | 0.072685 | 0.071578–0.076790 |
| Digits (10 classes) | Softmax | scikit-learn Newton–CG | 95.505273892 | 7.0716e-08 | 0.102909504 | 97.22% | 0.049034 | 0.047729–0.056769 |
| Digits (10 classes) | Softmax | scikit-learn SAGA | 95.505289746 | 3.2083e-03 | 0.102895440 | 97.22% | 39.163607 | 38.416965–41.295732 |
| Wine | Softmax | Project Newton–CG | 10.096344183 | 4.0118e-05 | 0.073890492 | 97.22% | 0.002923 | 0.002631–0.003040 |
| Wine | Softmax | scikit-learn Newton–CG | 10.096344182 | 3.0144e-07 | 0.073890356 | 97.22% | 0.003821 | 0.003106–0.005231 |
| Wine | Softmax | scikit-learn SAGA | 10.096344182 | 1.7951e-05 | 0.073890228 | 97.22% | 0.010681 | 0.010375–0.015145 |

## Solver work

The iteration column uses accepted Newton steps for the project solver, reported Newton iterations for the library Newton–CG, and epochs for SAGA. A dash indicates an unavailable library count or an inapplicable measure. SAGA uses zero Hessian–vector products. Counts measure work inside the fit.

| Dataset | Model | Solver | Iterations | CG iterations | HVPs | Objective calls | Gradient calls |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Digits 0 vs. 1 | Sigmoid | Project Newton–CG | 8 Newton steps | 82 | 82 | 9 | 9 |
| Digits 0 vs. 1 | Arctan | Project Newton–CG | 8 Newton steps | 69 | 69 | 9 | 9 |
| Digits 0 vs. 1 | Sigmoid | scikit-learn Newton–CG | 9 Newton steps | — | — | — | — |
| Digits 0 vs. 1 | Sigmoid | scikit-learn SAGA | 2,754 epochs | — | 0 | — | — |
| Breast Cancer | Sigmoid | Project Newton–CG | 8 Newton steps | 110 | 110 | 9 | 9 |
| Breast Cancer | Arctan | Project Newton–CG | 9 Newton steps | 100 | 100 | 10 | 10 |
| Breast Cancer | Sigmoid | scikit-learn Newton–CG | 10 Newton steps | — | — | — | — |
| Breast Cancer | Sigmoid | scikit-learn SAGA | 2,422 epochs | — | 0 | — | — |
| Digits (10 classes) | Softmax | Project Newton–CG | 8 Newton steps | 338 | 338 | 9 | 9 |
| Digits (10 classes) | Softmax | scikit-learn Newton–CG | 11 Newton steps | — | — | — | — |
| Digits (10 classes) | Softmax | scikit-learn SAGA | 14,954 epochs | — | 0 | — | — |
| Wine | Softmax | Project Newton–CG | 7 Newton steps | 79 | 79 | 8 | 8 |
| Wine | Softmax | scikit-learn Newton–CG | 9 Newton steps | — | — | — | — |
| Wine | Softmax | scikit-learn SAGA | 378 epochs | — | 0 | — | — |

## Convergence figures

The accompanying figures show the training gradient norm against iterations, cumulative HVPs, and elapsed fit time. Lines trace the project solver at initialization and at its accepted steps. The scikit-learn data supply final markers. The HVP figure includes the SAGA endpoint at zero HVPs and omits the library Newton–CG endpoints because their HVP counts are unavailable.

## Observed comparisons

- On ten-class Digits, the median times were 72.69 ms for project Newton–CG, 49.03 ms for scikit-learn Newton–CG, and 39.164 s for SAGA. All three correctly classified 350 of 360 test examples. Their final training objectives differed by at most 0.000016.
- On binary Digits, arctan used 69 HVPs and sigmoid used 82. Both took eight Newton steps and correctly classified 72 of 72 test examples.
- On Breast Cancer, arctan used 100 HVPs over nine Newton steps and sigmoid used 110 HVPs over eight. Arctan correctly classified 111 of 114 test examples, and sigmoid correctly classified 112. These counts and accuracies describe this split and regularization setting.
