"""Out-of-sample robustness and price-of-robustness experiments for RAWCP.

This module deliberately does not import COPT or the original RAWCP module.
Pass the existing ``generate_full_instance_new`` and ``solve_robust_rawcp``
functions to :func:`run_combined_experiment` from the driver notebook.

The experiment distinguishes three quantities:

* gross realized social welfare: sum_i v_i q_i for selected shippers;
* nominal model value: sum_i v'_i qbar_i minus route travel cost;
* price of robustness (PoR): loss of nominal model value relative to theta=0.

The theta=0 policy still uses the original robust-capacity constraints.  An
optional ``deterministic`` policy is obtained by solving a copied instance with
q_hat set to zero; it is included to demonstrate out-of-sample overload risk.
"""

from __future__ import annotations

import copy
import math
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd


Generator = Callable[..., Dict[str, Any]]
Solver = Callable[..., Dict[str, Any]]


def extract_routes(x_sol: Mapping[Tuple[int, int], float], n: int) -> List[List[int]]:
    """Recover depot-to-depot routes from an arc solution."""
    if x_sol is None:
        return []

    successors: Dict[int, List[int]] = {}
    for (i, j), value in x_sol.items():
        if i != j and float(value) > 0.5:
            successors.setdefault(int(i), []).append(int(j))

    starts = sorted(j for j in successors.get(0, []) if 1 <= j <= n)
    routes: List[List[int]] = []

    for start in starts:
        route = [0, start]
        current = start
        visited = {start}

        for _ in range(n + 1):
            candidates = successors.get(current, [])
            if not candidates:
                raise ValueError(f"Open route encountered after node {current}: {route}")

            next_node = candidates[0]
            route.append(next_node)

            if next_node == 0:
                break
            if next_node in visited:
                raise ValueError(f"Subtour/repeated node encountered: {route}")

            visited.add(next_node)
            current = next_node
        else:
            raise ValueError(f"Route extraction exceeded {n + 1} steps: {route}")

        if route[-1] != 0:
            raise ValueError(f"Route does not return to depot: {route}")
        routes.append(route)

    return routes


def served_customers(result: Mapping[str, Any], n: int) -> List[int]:
    """Return the selected shipper indices, preferring the solver output."""
    winners = result.get("winners")
    if winners is not None:
        return sorted(int(i) for i in winners)

    x_sol = result.get("x_sol") or {}
    return [
        i
        for i in range(1, n + 1)
        if any(float(x_sol.get((i, j), 0.0)) > 0.5 for j in range(n + 1) if j != i)
    ]


def route_travel_cost(instance: Mapping[str, Any], result: Mapping[str, Any]) -> float:
    """Calculate sum_ij t_ij x_ij for a returned solution."""
    t = np.asarray(instance["t"], dtype=float)
    x_sol = result.get("x_sol") or {}
    return float(
        sum(t[i, j] * float(value) for (i, j), value in x_sol.items() if i != j)
    )


def nominal_model_value(instance: Mapping[str, Any], result: Mapping[str, Any]) -> float:
    """Evaluate a solution under the nominal objective used by Model (14)."""
    n = int(instance["n"])
    winners = served_customers(result, n)
    v_prime = np.asarray(instance["v_prime"], dtype=float)
    q_bar = np.asarray(instance["q_bar"], dtype=float)
    gross_value = float(sum(v_prime[i] * q_bar[i] for i in winners))
    return gross_value - route_travel_cost(instance, result)


def worst_case_model_value(
    instance: Mapping[str, Any],
    result: Mapping[str, Any],
    gamma_eval: int,
) -> float:
    """Evaluate the Bertsimas-Sim worst-case value at a fixed evaluation budget."""
    n = int(instance["n"])
    winners = served_customers(result, n)
    v_prime = np.asarray(instance["v_prime"], dtype=float)
    q_hat = np.asarray(instance["q_hat"], dtype=float)
    deviations = sorted(
        (float(v_prime[i] * q_hat[i]) for i in winners), reverse=True
    )
    gamma = max(0, min(int(gamma_eval), len(deviations)))
    return nominal_model_value(instance, result) - float(sum(deviations[:gamma]))


def generate_oos_scenarios(
    instance: Mapping[str, Any],
    num_scenarios: int,
    seed: int,
    scenario_type: str = "uniform",
    stress_theta: float = 0.5,
) -> np.ndarray:
    """Generate common out-of-sample demand scenarios.

    ``uniform`` samples the full interval independently.
    ``downside`` samples only [qbar-qhat, qbar] and targets objective risk.
    ``upside`` samples only [qbar, qbar+qhat] and targets capacity risk.
    ``budgeted_downside`` perturbs at most ceil(stress_theta*n) random shippers.
    """
    if num_scenarios <= 0:
        raise ValueError("num_scenarios must be positive")

    n = int(instance["n"])
    q_bar = np.asarray(instance["q_bar"], dtype=float)
    q_hat = np.asarray(instance["q_hat"], dtype=float)
    rng = np.random.default_rng(seed)
    scenarios = np.repeat(q_bar[None, :], num_scenarios, axis=0)

    if scenario_type == "uniform":
        scenarios[:, 1:] = rng.uniform(
            q_bar[1:] - q_hat[1:],
            q_bar[1:] + q_hat[1:],
            size=(num_scenarios, n),
        )
    elif scenario_type == "downside":
        scenarios[:, 1:] = rng.uniform(
            q_bar[1:] - q_hat[1:], q_bar[1:], size=(num_scenarios, n)
        )
    elif scenario_type == "upside":
        scenarios[:, 1:] = rng.uniform(
            q_bar[1:], q_bar[1:] + q_hat[1:], size=(num_scenarios, n)
        )
    elif scenario_type == "budgeted_downside":
        gamma = min(n, max(0, int(math.ceil(stress_theta * n))))
        for s in range(num_scenarios):
            if gamma == 0:
                continue
            selected = rng.choice(np.arange(1, n + 1), size=gamma, replace=False)
            scenarios[s, selected] = rng.uniform(
                q_bar[selected] - q_hat[selected], q_bar[selected]
            )
    else:
        raise ValueError(f"Unknown scenario_type: {scenario_type}")

    scenarios[:, 0] = 0.0
    return scenarios


def evaluate_solution_scenarios(
    instance: Mapping[str, Any],
    result: Mapping[str, Any],
    scenarios: np.ndarray,
) -> pd.DataFrame:
    """Evaluate one fixed solution in a common matrix of realized demands."""
    n = int(instance["n"])
    capacity = float(instance["capacity"])
    v = np.asarray(instance["v"], dtype=float)
    b = np.asarray(instance["b"], dtype=float)
    winners = served_customers(result, n)
    routes = extract_routes(result.get("x_sol") or {}, n)

    if scenarios.ndim != 2 or scenarios.shape[1] != n + 1:
        raise ValueError(f"scenarios must have shape (S, {n + 1})")

    if winners:
        idx = np.asarray(winners, dtype=int)
        gross_welfare = scenarios[:, idx] @ v[idx]
        platform_revenue = scenarios[:, idx] @ b[idx]
        agent_surplus = scenarios[:, idx] @ (v[idx] - b[idx])
    else:
        count = scenarios.shape[0]
        gross_welfare = np.zeros(count)
        platform_revenue = np.zeros(count)
        agent_surplus = np.zeros(count)

    if routes:
        route_loads = np.column_stack(
            [scenarios[:, [i for i in route if i != 0]].sum(axis=1) for route in routes]
        )
        route_overloads = np.maximum(route_loads - capacity, 0.0)
        total_overload = route_overloads.sum(axis=1)
        max_overload = route_overloads.max(axis=1)
    else:
        total_overload = np.zeros(scenarios.shape[0])
        max_overload = np.zeros(scenarios.shape[0])

    return pd.DataFrame(
        {
            "scenario_id": np.arange(scenarios.shape[0]),
            "gross_welfare": gross_welfare,
            "platform_revenue": platform_revenue,
            "agent_surplus": agent_surplus,
            "is_feasible": total_overload <= 1e-8,
            "total_overload": total_overload,
            "max_overload": max_overload,
        }
    )


def _lower_tail_mean(values: np.ndarray, probability: float = 0.05) -> float:
    """Mean of the lowest probability mass (lower-tail CVaR-style statistic)."""
    values = np.sort(np.asarray(values, dtype=float))
    count = max(1, int(math.ceil(probability * len(values))))
    return float(values[:count].mean())


def summarize_scenario_results(frame: pd.DataFrame) -> Dict[str, float]:
    """Summarize scenario-level outcomes for one instance and policy."""
    summary: Dict[str, float] = {}
    for metric in ("gross_welfare", "platform_revenue", "agent_surplus"):
        values = frame[metric].to_numpy(dtype=float)
        summary[f"mean_{metric}"] = float(values.mean())
        summary[f"std_{metric}"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        summary[f"p05_{metric}"] = float(np.quantile(values, 0.05))
        summary[f"lower_tail_mean_{metric}"] = _lower_tail_mean(values, 0.05)
        summary[f"min_{metric}"] = float(values.min())

    summary["feasibility_rate"] = float(frame["is_feasible"].mean())
    summary["violation_rate"] = 1.0 - summary["feasibility_rate"]
    summary["mean_total_overload"] = float(frame["total_overload"].mean())
    summary["mean_overload_when_violated"] = (
        float(frame.loc[~frame["is_feasible"], "total_overload"].mean())
        if (~frame["is_feasible"]).any()
        else 0.0
    )
    return summary


def solve_instance_policies(
    instance: Mapping[str, Any],
    solver_fn: Solver,
    theta_values: Sequence[float],
    time_limit: float,
    include_deterministic: bool = True,
    solver_kwargs: Mapping[str, Any] | None = None,
) -> Dict[str, Dict[str, Any]]:
    """Solve all theta policies on the same instance."""
    solver_kwargs = dict(solver_kwargs or {})
    policies: Dict[str, Dict[str, Any]] = {}

    if include_deterministic:
        deterministic_instance = copy.deepcopy(dict(instance))
        deterministic_instance["q_hat"] = np.zeros_like(instance["q_hat"], dtype=float)
        start = time.perf_counter()
        result = solver_fn(
            deterministic_instance,
            theta=0.0,
            time_limit=time_limit,
            **solver_kwargs,
        )
        policies["deterministic"] = {
            "theta": np.nan,
            "result": result,
            "solve_time": time.perf_counter() - start,
        }

    for theta in theta_values:
        start = time.perf_counter()
        result = solver_fn(
            copy.deepcopy(dict(instance)),
            theta=float(theta),
            time_limit=time_limit,
            **solver_kwargs,
        )
        policies[f"robust_{float(theta):.4f}"] = {
            "theta": float(theta),
            "result": result,
            "solve_time": time.perf_counter() - start,
        }

    return policies


def run_combined_experiment(
    generator_fn: Generator,
    solver_fn: Solver,
    base_params: Mapping[str, Any],
    n: int,
    theta_values: Sequence[float],
    num_instances: int = 10,
    num_scenarios: int = 200,
    time_limit: float = 300,
    seed_base: int = 20260,
    scenario_types: Sequence[str] = ("uniform", "downside", "upside"),
    stress_theta: float = 0.5,
    include_deterministic: bool = True,
    solver_kwargs: Mapping[str, Any] | None = None,
    verbose: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run the combined PoR and out-of-sample experiment.

    Returns
    -------
    instance_summary:
        One row per instance, policy and scenario type.  This is the correct
        table on which to calculate across-instance confidence intervals.
    scenario_detail:
        One row per individual scenario, useful for diagnostic plots.
    """
    theta_values = tuple(float(x) for x in theta_values)
    if 0.0 not in theta_values:
        raise ValueError("theta_values must contain 0.0 for the PoR baseline")

    summary_rows: List[Dict[str, Any]] = []
    detail_frames: List[pd.DataFrame] = []

    for instance_id in range(1, num_instances + 1):
        instance_seed = seed_base + instance_id
        params = dict(base_params)
        params["seed"] = instance_seed
        # A distinct demand seed also prevents the generator's global RNG reset
        # from making v, d_bar and d_hat identical across generated instances.
        params["actual_demand_seed"] = seed_base + 100_000 + instance_id
        instance = generator_fn(n=n, **params)

        if verbose:
            print(f"Instance {instance_id}/{num_instances}: solving policies...")

        policies = solve_instance_policies(
            instance=instance,
            solver_fn=solver_fn,
            theta_values=theta_values,
            time_limit=time_limit,
            include_deterministic=include_deterministic,
            solver_kwargs=solver_kwargs,
        )

        baseline = policies["robust_0.0000"]["result"]
        baseline_nominal = nominal_model_value(instance, baseline)
        gamma_eval = int(math.ceil(stress_theta * n))

        for scenario_index, scenario_type in enumerate(scenario_types):
            scenarios = generate_oos_scenarios(
                instance=instance,
                num_scenarios=num_scenarios,
                seed=seed_base + 1_000_000 + instance_id * 100 + scenario_index,
                scenario_type=scenario_type,
                stress_theta=stress_theta,
            )

            for policy_name, policy in policies.items():
                result = policy["result"]
                if result.get("x_sol") is None:
                    raise RuntimeError(
                        f"No solution available for instance {instance_id}, policy {policy_name}"
                    )

                evaluated = evaluate_solution_scenarios(instance, result, scenarios)
                theta = policy["theta"]
                label = "Deterministic" if policy_name == "deterministic" else f"theta={theta:g}"
                evaluated.insert(0, "scenario_type", scenario_type)
                evaluated.insert(0, "theta", theta)
                evaluated.insert(0, "policy_label", label)
                evaluated.insert(0, "policy", policy_name)
                evaluated.insert(0, "instance_seed", instance_seed)
                evaluated.insert(0, "instance_id", instance_id)
                detail_frames.append(evaluated)

                nominal_value = nominal_model_value(instance, result)
                por = (
                    np.nan
                    if policy_name == "deterministic"
                    else (baseline_nominal - nominal_value)
                    / max(abs(baseline_nominal), 1e-8)
                    * 100.0
                )
                row: Dict[str, Any] = {
                    "instance_id": instance_id,
                    "instance_seed": instance_seed,
                    "policy": policy_name,
                    "policy_label": label,
                    "theta": theta,
                    "scenario_type": scenario_type,
                    "solve_time": float(policy["solve_time"]),
                    "solver_status": result.get("status"),
                    "winner_count": len(served_customers(result, n)),
                    "vehicle_count": len(extract_routes(result["x_sol"], n)),
                    "travel_cost": route_travel_cost(instance, result),
                    "nominal_model_value": nominal_value,
                    "price_of_robustness_pct": por,
                    "worst_case_model_value": worst_case_model_value(
                        instance, result, gamma_eval
                    ),
                    "gamma_eval": gamma_eval,
                }
                row.update(summarize_scenario_results(evaluated))
                summary_rows.append(row)

    return pd.DataFrame(summary_rows), pd.concat(detail_frames, ignore_index=True)


def aggregate_instance_results(instance_summary: pd.DataFrame) -> pd.DataFrame:
    """Aggregate instance-level results and form normal-approximation 95% CIs."""
    group_cols = ["policy", "policy_label", "theta", "scenario_type"]
    metrics = [
        "solve_time",
        "winner_count",
        "vehicle_count",
        "travel_cost",
        "nominal_model_value",
        "price_of_robustness_pct",
        "worst_case_model_value",
        "mean_gross_welfare",
        "p05_gross_welfare",
        "lower_tail_mean_gross_welfare",
        "mean_platform_revenue",
        "p05_platform_revenue",
        "lower_tail_mean_platform_revenue",
        "mean_agent_surplus",
        "p05_agent_surplus",
        "feasibility_rate",
        "violation_rate",
        "mean_total_overload",
        "mean_overload_when_violated",
    ]

    rows: List[Dict[str, Any]] = []
    grouped = instance_summary.groupby(group_cols, dropna=False, sort=False)
    for keys, frame in grouped:
        row = dict(zip(group_cols, keys))
        row["num_instances"] = int(frame["instance_id"].nunique())
        for metric in metrics:
            values = frame[metric].dropna().to_numpy(dtype=float)
            if len(values) == 0:
                row[f"{metric}_mean"] = np.nan
                row[f"{metric}_ci95"] = np.nan
                continue
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_ci95"] = (
                1.96 * float(values.std(ddof=1)) / math.sqrt(len(values))
                if len(values) > 1
                else 0.0
            )
        rows.append(row)

    return pd.DataFrame(rows)


def save_experiment_results(
    output_dir: str | Path,
    instance_summary: pd.DataFrame,
    scenario_detail: pd.DataFrame,
    aggregate_summary: pd.DataFrame,
) -> Dict[str, Path]:
    """Save the three experiment tables as CSV files."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "instance_summary": output_dir / "instance_summary.csv",
        "scenario_detail": output_dir / "scenario_detail.csv",
        "aggregate_summary": output_dir / "aggregate_summary.csv",
    }
    instance_summary.to_csv(paths["instance_summary"], index=False)
    scenario_detail.to_csv(paths["scenario_detail"], index=False)
    aggregate_summary.to_csv(paths["aggregate_summary"], index=False)
    return paths