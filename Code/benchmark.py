"""Run from the repository root with python Code/benchmark.py."""

import argparse
import io
import json
import platform
import warnings
from contextlib import redirect_stdout
from functools import partial
from importlib.metadata import version
from inspect import signature
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_info, threadpool_limits

from datasets import (
    prepare_binary_digits,
    prepare_breast_cancer,
    prepare_multiclass_digits,
    prepare_wine,
)
from main import (
    arctan_activation,
    arctan_curvature,
    binary_sigmoid_metrics,
    multiclass_softmax_metrics,
    sigmoid,
    train_binary_arctan,
    train_binary_sigmoid,
    train_multiclass_softmax,
)
from newton_cg import newton_cg_optimize
from softmax import one_hot_encode, project_gauge


REGULARIZATION_LAMBDA = 1.0
REFERENCE_C = 1.0 / REGULARIZATION_LAMBDA
DATASETS = (
    ("digits_0_vs_1", prepare_binary_digits),
    ("breast_cancer", prepare_breast_cancer),
    ("digits_10_classes", prepare_multiclass_digits),
    ("wine", prepare_wine),
)


def main():
    parser = argparse.ArgumentParser(description="Time the COT 5615 solver comparisons.")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path("benchmark_results.json"))
    args = parser.parse_args()
    if args.repeats < 1 or args.warmups < 0:
        parser.error("Use at least one repeat and zero or more warm-ups.")

    # im reserving the output name so a past run cannot get overwritten.
    try:
        with args.output.open("x", encoding="utf-8") as output_file:
            json.dump({"complete": False, "datasets": []}, output_file)
    except FileExistsError:
        parser.error(f"{args.output} already exists. Use --output for a new run.")

    with threadpool_limits(limits=1):
        results = {
            "complete": False,
            "platform": platform.platform(),
            "processor": platform.processor() or platform.machine(),
            "python": platform.python_version(),
            "packages": {
                package: version(package)
                for package in ("numpy", "scipy", "scikit-learn", "threadpoolctl")
            },
            "thread_pools": threadpool_info(),
            "requested_threads_per_pool": 1,
            "timed_fits_per_configuration": args.repeats,
            "warmups_per_configuration": args.warmups,
            "test_fraction": 0.20,
            "split_seed": 42,
            "lambda": REGULARIZATION_LAMBDA,
            "scikit_learn_C": REFERENCE_C,
            "project_newton_cg_settings": {
                name: parameter.default
                for name, parameter in signature(newton_cg_optimize).parameters.items()
                if parameter.default is not parameter.empty
            },
            "datasets": [],
        }
        for dataset_name, prepare_dataset in DATASETS:
            data = prepare_dataset()
            dataset = describe_dataset(dataset_name, data)
            results["datasets"].append(dataset)

            for model, solver, fit in prepare_fits(data):
                print(f"{dataset_name} | {model} | {solver}", flush=True)
                for _ in range(args.warmups):
                    fit()

                configuration = {"model": model, "solver": solver, "runs": []}
                dataset["configurations"].append(configuration)
                for repeat in range(1, args.repeats + 1):
                    run = fit()
                    run["repeat"] = repeat
                    configuration["runs"].append(run)
                    save_results(args.output, results)
                    print(
                        f"  {repeat}/{args.repeats} | {run['fit_seconds']:.4f} s | {run['status']}",
                        flush=True,
                    )

                configuration["median_fit_seconds"] = median(
                    run["fit_seconds"] for run in configuration["runs"]
                )
                save_results(args.output, results)

    results["complete"] = True
    save_results(args.output, results)
    print(f"\nSaved {args.output.resolve()}")


def describe_dataset(dataset_name, data):
    X_train, y_train, _, y_test = data
    return {
        "name": dataset_name,
        "feature_columns": int(X_train.shape[1] - 1),
        "augmented_columns": int(X_train.shape[1]),
        "train_class_counts": np.bincount(y_train).tolist(),
        "test_class_counts": np.bincount(y_test).tolist(),
        "test_labels": y_test.tolist(),
        "configurations": [],
    }


def prepare_fits(data):
    X_train, y_train, X_test, y_test = data
    num_classes = len(np.unique(y_train))
    if num_classes == 2:
        model = "sigmoid"
        project_models = (("sigmoid", train_binary_sigmoid), ("arctan", train_binary_arctan))
        evaluate_standard = partial(binary_sigmoid_metrics, *data)
    else:
        model = "softmax"
        project_models = (("softmax", train_multiclass_softmax),)
        Y_train = one_hot_encode(y_train, num_classes)
        Y_test = one_hot_encode(y_test, num_classes)
        evaluate_standard = partial(multiclass_softmax_metrics, X_train, Y_train, X_test, Y_test)

    for project_model, trainer in project_models:
        yield project_model, "project_newton_cg", partial(
            fit_project, trainer, project_model, data, evaluate_standard
        )

    # sklearn fits b itself, so im passing only the scaled feature columns.
    train_features = np.ascontiguousarray(X_train[:, :-1])
    for solver in ("newton-cg", "saga"):
        yield model, f"sklearn_{solver}", partial(
            fit_reference, solver, model, train_features, y_train, evaluate_standard
        )


def fit_project(trainer, model, data, evaluate_standard):
    # The trainer already times the Newton-CG call. Printing and metrics are outside it.
    with redirect_stdout(io.StringIO()):
        fit = trainer(*data, REGULARIZATION_LAMBDA)

    if model == "arctan":
        metrics = {
            "training_objective": fit["history"][-1]["objective"],
            "gradient_norm": fit["history"][-1]["gradient_norm"],
            "test_log_loss": None,
            "test_accuracy": fit["test_accuracy"],
        }
    else:
        metrics = evaluate_standard(fit["weights"], REGULARIZATION_LAMBDA)

    if model in ("sigmoid", "arctan"):
        X_train, _, X_test, _ = data
        weights = fit["weights"]
        activation = arctan_activation if model == "arctan" else sigmoid
        test_probabilities = activation(X_test @ weights)  # z_n for the positive class.
        metrics["test_positive_probabilities"] = test_probabilities.tolist()
        training_scores = X_train @ weights  # u_n for the training examples.
        if model == "arctan":
            curvature = arctan_curvature(training_scores)
        else:
            probabilities = sigmoid(training_scores)
            curvature = probabilities * (1.0 - probabilities)
        metrics["training_score_curvature"] = curvature.tolist()

    return {
        "fit_seconds": fit["runtime"],
        "status": fit["status"],
        "metrics": metrics,
        "iterations": fit["outer_iterations"],
        "iteration_unit": "accepted Newton step",
        "counts": {
            "objective": fit["objective_calls"],
            "gradient": fit["gradient_calls"],
            "cg_iterations": fit["cg_iterations"],
            "hvp": fit["hvp_calls"],
        },
        "history_kind": "newton_steps",
        "history": fit["history"],
    }


def fit_reference(solver, model, train_features, y_train, evaluate_standard):
    # Same settings as the standard-model comparisons in main.py.
    tolerance = 1.0e-7 if model == "softmax" and solver == "saga" else 1.0e-8
    estimator = LogisticRegression(
        solver=solver, C=REFERENCE_C, fit_intercept=True, tol=tolerance,
        max_iter=20000, random_state=42,
    )
    with warnings.catch_warnings(record=True) as fit_warnings:
        warnings.simplefilter("always")
        start = perf_counter()
        estimator.fit(train_features, y_train)
        elapsed = perf_counter() - start

    if model == "softmax":
        # Put class k in column k of W and its intercept in the last row.
        weights = project_gauge(np.vstack((estimator.coef_.T, estimator.intercept_)))
    else:
        weights = np.concatenate((estimator.coef_[0], estimator.intercept_))
    metrics = evaluate_standard(weights, REGULARIZATION_LAMBDA)
    iterations = int(estimator.n_iter_[0])
    counts = {
        "objective": None,
        "gradient": None,
        "cg_iterations": None,
        "hvp": 0 if solver == "saga" else None,
    }

    # sklearn reports the final fit and iteration count through its public API.
    final_point = {
        "iteration": iterations,
        "objective": metrics["training_objective"],
        "gradient_norm": metrics["gradient_norm"],
        "elapsed_seconds": elapsed,
        "counts": counts,
    }
    return {
        "fit_seconds": elapsed,
        "status": "fit_warning" if fit_warnings else "completed",
        "warnings": [f"{entry.category.__name__}: {entry.message}" for entry in fit_warnings],
        "settings": {"tol": tolerance, "max_iter": estimator.max_iter, "seed": estimator.random_state},
        "metrics": metrics,
        "iterations": iterations,
        "iteration_unit": "epoch" if solver == "saga" else "Newton iteration",
        "counts": counts,
        "history_kind": "final_point_only",
        "history": [final_point],
    }


def save_results(path, results):
    # Replace the checkpoint only after the next complete JSON file is written.
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False
    ) as output_file:
        temp_path = Path(output_file.name)
        try:
            json.dump(results, output_file, indent=2, allow_nan=False)
        except BaseException:
            output_file.close()
            temp_path.unlink()
            raise
    temp_path.replace(path)


if __name__ == "__main__":
    main()
