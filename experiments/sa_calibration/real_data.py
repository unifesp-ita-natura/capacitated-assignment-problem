"""Roda o SA calibrado (200k e 1M iterações) e o MIP de referência na instância dos dados reais."""

from __future__ import annotations

import argparse
import itertools
import random
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml
from pydantic import BaseModel, Field

from experiments.sa_calibration.compare_solvers import environment
from src.calibration import io
from src.calibration.config import BudgetSettings, MipSettings
from src.calibration.gap import MipReference, compute_gap, mip_reference
from src.calibration.mip import solve_mip
from src.calibration.runner import RunSpec, SARun, expand_specs, run_many, run_record
from src.pipeline.real_instance import build_instance_for_cycles
from src.solver.heuristics.simulated_annealing import AnnealingParams, solve
from src.solver.inputs import ProblemInstance

DEFAULT_CONFIG = "configs/experiments/sa_calibration/real_data.yaml"
PHASE = "real"
BASELINE_ID = "default_repo"
MIP_FILE = "mip_reference.json"
SANITY_FILE = "sanity_check.json"


class RealMipSettings(BaseModel):
    """Como o MIP de referência é resolvido nos dados reais."""

    solver: str = "appsi_gurobi"
    mip_rel_gap: float = Field(default=1e-4, ge=0)
    time_limit: float = Field(default=3600, gt=0)
    extra_options: dict[str, float | int | str] = {}


class RealDataConfig(BaseModel):
    """Esquema do YAML `configs/experiments/sa_calibration/real_data.yaml`."""

    experiment_name: str
    description: dict = {}
    pipeline_config: str = "configs/pipeline.yaml"
    n_cycles: int = Field(default=6, gt=0)
    max_sectors: int | None = None  # None = todos os setores
    lower_bound: float | None = None  # LB conhecido do MIP, se não houver mip_reference.json
    sanity: dict[str, float | int] = {}  # {seed, expected_objective} do SA padrão no documento
    output_dir: str
    n_workers: int = Field(default=0, ge=0)
    budgets: list[int]
    trace_every: int = Field(default=5000, gt=0)
    mip: RealMipSettings = RealMipSettings()
    sa_seeds: list[int]
    sa_configs: dict[str, dict[str, float | str]]


@dataclass(frozen=True)
class RealCase:
    """A instância real com o nome e o `to_instance()` que o runner e o MIP esperam."""

    name: str
    instance: ProblemInstance

    def to_instance(self) -> ProblemInstance:
        """A instância pronta para o SA e para o MIP."""
        return self.instance


def load_real_config(path: str | Path) -> RealDataConfig:
    """Lê e valida o YAML do experimento."""
    with open(path) as f:
        return RealDataConfig.model_validate(yaml.safe_load(f))


def build_case(config: RealDataConfig) -> RealCase:
    """Monta a instância real com o mesmo código do `sa_certified_gap` (previsão do pipeline)."""
    instance = build_instance_for_cycles(
        Path(config.pipeline_config), config.n_cycles, config.max_sectors
    )
    print(f"Instância real: {len(instance.sectors)} setores, {len(instance.days)} dias", flush=True)
    return RealCase(f"real{len(instance.sectors)}", instance)


def cmd_check(config: RealDataConfig, case: RealCase) -> None:
    """SA padrão com a seed do documento: confirma que a instância é a mesma da Seção 5.3."""
    seed = int(config.sanity.get("seed", 42))
    expected = config.sanity.get("expected_objective")
    found = solve(case.instance, params=AnnealingParams(), rng=random.Random(seed))
    record = {"seed": seed, "objective": found.objective, "expected": expected}
    io.write_json(Path(config.output_dir) / SANITY_FILE, record)
    print(f"[check] SA padrão, seed {seed}: {found.objective:.1f} (documento: {expected})")
    if expected is not None and abs(found.objective - expected) > 1.0:
        raise SystemExit("[check] instância diferente da do documento: confira o pipeline_config")


def cmd_mip(config: RealDataConfig, case: RealCase) -> None:
    """Resolve o MIP de referência uma vez e grava `mip_reference.json` (pula se já existe)."""
    output_dir = Path(config.output_dir)
    path = output_dir / MIP_FILE
    if path.exists():
        print(f"[mip] {path} já existe; apague para resolver de novo", flush=True)
        return
    io.write_json(output_dir / "env_mip.json", environment())
    mip = config.mip
    settings = MipSettings(
        solver=mip.solver, mip_rel_gap=mip.mip_rel_gap, extra_options=mip.extra_options
    )
    outcome = solve_mip(case, settings, mip.time_limit)
    io.write_json(path, outcome.to_dict())
    print(
        f"[mip] {outcome.termination} UB={outcome.upper_bound} LB={outcome.lower_bound} "
        f"gap={outcome.gap} t={outcome.time:.1f}s",
        flush=True,
    )


def budget_configs(config: RealDataConfig, budget: int) -> dict[str, dict]:
    """As configurações do YAML com o orçamento no id (ex.: `lhs_32_range@200k`)."""
    return {f"{name}@{budget // 1000}k": values for name, values in config.sa_configs.items()}


def _printer(total: int):
    counter = itertools.count(1)

    def report(run: SARun) -> None:
        print(
            f"[sa] {next(counter)}/{total} {run.spec.config_id} seed={run.spec.seed} "
            f"obj={run.result.objective:.1f} feasible={run.result.feasible} "
            f"it={run.result.iterations} t={run.result.time:.1f}s",
            flush=True,
        )

    return report


def run_baseline(config: RealDataConfig, case: RealCase, path: Path) -> None:
    """O SA com os parâmetros padrão do repositório (o que o pipeline usa hoje)."""
    done = io.done_keys(path)
    for seed in config.sa_seeds:
        spec = RunSpec(PHASE, BASELINE_ID, {}, case.name, seed)
        if spec.key in done:
            continue
        params = AnnealingParams()
        result = solve(case.instance, params=params, rng=random.Random(seed))
        run = SARun(spec=spec, params=params, result=result, trace=[])
        io.append_run(path, run_record(run))
        _printer(len(config.sa_seeds))(run)


def run_budget(config: RealDataConfig, case: RealCase, path: Path, budget: int) -> None:
    """As configurações calibradas com `budget` iterações, só as seeds que faltam."""
    output_dir = Path(config.output_dir)
    specs = expand_specs(PHASE, budget_configs(config, budget), [case.name], config.sa_seeds)
    done = io.done_keys(path)
    todo = [spec for spec in specs if spec.key not in done]
    print(f"[sa] orçamento {budget}: {len(specs) - len(todo)} feitas, {len(todo)} a rodar")
    report = _printer(len(todo))

    def on_result(run: SARun) -> None:
        io.write_trace(io.trace_path(output_dir, run.spec), run.trace)
        io.append_run(path, run_record(run))
        report(run)

    settings = BudgetSettings(max_iterations=budget, trace_every=config.trace_every)
    run_many({case.name: case}, todo, settings, config.n_workers, on_result)


def cmd_sa(config: RealDataConfig, case: RealCase) -> None:
    """Linha de base (default) e depois cada orçamento; retoma de onde parou."""
    output_dir = Path(config.output_dir)
    io.write_json(output_dir / "env_sa.json", environment())
    path = io.runs_path(output_dir, PHASE)
    run_baseline(config, case, path)
    for budget in config.budgets:
        run_budget(config, case, path, budget)


def summarize_runs(runs: pd.DataFrame) -> pd.DataFrame:
    """Média, desvio, mínimo e P90 do gap e do tempo por configuração."""
    grouped = runs.groupby("config_id", sort=False)
    summary = grouped.agg(
        n=("seed", "count"),
        feasible=("feasible", "mean"),
        iterations=("iterations", "mean"),
        objective_mean=("objective", "mean"),
        gap_mean=("gap", "mean"),
        gap_std=("gap", "std"),
        gap_min=("gap", "min"),
        gap_p90=("gap", lambda s: s.quantile(0.9)),
        time_mean_s=("time", "mean"),
    )
    return summary.reset_index()


def cmd_report(config: RealDataConfig, case: RealCase) -> None:
    """`runs_real.csv` + `mip_reference.json` -> `summary.csv`/`.md` com o gap de cada config."""
    output_dir = Path(config.output_dir)
    reference = _reference(output_dir / MIP_FILE, config.lower_bound)
    runs = io.read_runs([io.runs_path(output_dir, PHASE)])
    runs["gap"] = [
        compute_gap(obj, bool(feas), reference.value)
        for obj, feas in zip(runs["objective"], runs["feasible"], strict=True)
    ]
    summary = summarize_runs(runs)
    summary.insert(1, "z_ref", reference.value)
    summary.insert(2, "z_ref_kind", reference.kind)
    io.write_table(summary, output_dir / "summary.csv")
    print(io.to_markdown(summary))


def _reference(path: Path, lower_bound: float | None) -> MipReference:
    """Ótimo do MIP se fechou, senão o limite inferior; sem JSON, o `lower_bound` do YAML."""
    if path.exists():
        return mip_reference({**io.read_json(path), "instance": "real"})
    if lower_bound is None:
        raise SystemExit(f"Falta {path} ou `lower_bound` no YAML.")
    return MipReference("real", lower_bound, "lower_bound", None, None)


def cmd_all(config: RealDataConfig, case: RealCase) -> None:
    """MIP primeiro (sem o SA disputando núcleos), depois o SA e o relatório."""
    cmd_check(config, case)
    cmd_mip(config, case)
    cmd_sa(config, case)
    cmd_report(config, case)


COMMANDS = {"check": cmd_check, "mip": cmd_mip, "sa": cmd_sa, "report": cmd_report, "all": cmd_all}


def main(argv: Sequence[str] | None = None) -> None:
    """`python -m experiments.sa_calibration.real_data <check|mip|sa|report|all> [--config ...]`."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=list(COMMANDS))
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--budgets", type=int, nargs="+", help="sobrescreve `budgets` do YAML")
    args = parser.parse_args(argv)
    warnings.filterwarnings("ignore", category=UserWarning, module="src.forecasting")
    config = load_real_config(args.config)
    if args.budgets:
        config = config.model_copy(update={"budgets": args.budgets})
    COMMANDS[args.command](config, build_case(config))


if __name__ == "__main__":
    main()
