# SA calibrado nos dados reais — instruções para rodar

Pedido do professor: o SA foi calibrado com 40 e 80 setores, mas nos dados reais
(568 setores) rodou com os parâmetros padrão (~1.146 iterações, 0,12 s) e ficou
127,7% acima do limite inferior. Precisamos rodar **o SA calibrado com 200 mil e
1 milhão de iterações nos dados reais** para a comparação SA × MIP ser justa.

- Script: `experiments/sa_calibration/real_data.py`
- Config: `configs/experiments/sa_calibration/real_data.yaml`
- Saída: `experiments/sa_calibration/outputs/real_data_hierarchical/`

A instância é a mesma da Seção 5.3 do relatório: o código do `experiments/sa_certified_gap`
(`build_instance_for_cycles`) com o `configs/pipeline.yaml` do `main` (previsão hierárquica,
568 setores, 6 ciclos). **Rode a partir do `main`**: o `fine-tuning` usa previsão `naive` e
gera outra instância (As-Is 56.729 em vez de 47.583). A referência do gap é o melhor limite
inferior do Gurobi em 2 h (16.283), já no YAML, então não é preciso rodar o MIP.

## O que roda

| etapa | o quê | custo estimado |
|---|---|---|
| `check` | SA padrão com seed 42; tem que dar 37.077 (o valor do documento) | < 1 s + previsão |
| `mip` | *opcional*: MIP de referência novo (o `report` usa o LB 16.283 do YAML se ele não existir) | **pesado em memória** (≥ 16 GB) |
| `sa` | default do repo (linha de base) + `lhs_32_range` e `tuned_peak_std` × {200k, 1M} × 8 seeds | ~0,1 ms/iteração → ~35 min num núcleo, ~10 min com 4 |
| `report` | junta tudo em `summary.csv` / `summary.md` (gap médio, desvio, mínimo, P90, tempo) | segundos |


## Passo a passo

```bash
git fetch origin
git switch -c sa-real-data origin/main    # os arquivos novos (não rastreados) vêm junto
uv sync --extra forecast

# 1) Confere a instância: o SA padrão com seed 42 tem que dar 37.077 (para se não der)
uv run --extra forecast python -m experiments.sa_calibration.real_data check

# 2) SA calibrado, 200k e 1M (retoma de onde parou)
uv run --extra forecast python -m experiments.sa_calibration.real_data sa

# 3) Gap contra o limite inferior de 16.283
uv run --extra forecast python -m experiments.sa_calibration.real_data report
```

## O que mandar de volta

Da pasta `experiments/sa_calibration/outputs/real_data/`:

- `sanity_check.json` (confirmação da instância)
- `runs_real.csv` (uma linha por execução do SA)
- `summary.csv` / `summary.md`
- `env_sa.json` (máquina e versões, para o relatório)

Os traços em `sa_runs/` são opcionais (servem para o gráfico de convergência).

## Cuidados

- **Viabilidade:** confira a coluna `feasible` em `summary.csv`. O ρ = 146 do `lhs_32` foi
  calibrado em 40/80 setores e o REPORT.md (Limitação 1) avisa que o valor absoluto pode
  não se transferir para ~800 setores. Execuções inviáveis entram com gap 100%.
- **Referência:** `z_ref_kind` diz se o gap foi medido contra o ótimo provado (`optimal`)
  ou contra o limite inferior (`lower_bound`). Contra o LB o gap é um limite superior do
  gap real.
- Não rode o `mip` e o `sa` ao mesmo tempo na mesma máquina: os tempos do SA ficam
  distorcidos.
