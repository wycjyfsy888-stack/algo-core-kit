# algo-core-kit

[![CI](https://github.com/wycjyfsy888-stack/algo-core-kit/actions/workflows/ci.yml/badge.svg)](https://github.com/wycjyfsy888-stack/algo-core-kit/actions/workflows/ci.yml)
[![Release](https://img.shields.io/badge/Release-v0.1.0-1B365D?style=flat-square)](https://github.com/wycjyfsy888-stack/algo-core-kit/releases)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-00A087?style=flat-square)](LICENSE)

接口统一、零外部重依赖（仅依赖 `numpy`）、自带多随机种子基准评测与严格 `pytest` 验证的 Python 核心算法库，涵盖二维栅格路径规划（`A*`、`RRT*`）与连续黑盒优化（`SA`、`PSO`）。

## 目录结构

```text
algo-core-kit/
├── planning/              # 二维栅格路径规划模块 (A*, Informed RRT*)
│   ├── base.py            # PlanResult、精确线段碰撞检测与路径指标计算
│   ├── astar.py           # AStarPlanner & plan()
│   └── rrt_star.py        # RRTStarPlanner & plan()
├── optimization/          # 连续黑盒全局优化模块 (SA, PSO)
│   ├── base.py            # OptimizeResult 与边界校验/反射处理
│   ├── sa.py              # SimulatedAnnealing & solve()
│   └── pso.py             # ParticleSwarmOptimizer & solve()
├── benchmarks/            # 自动基准评测与标准 CSV 导出
│   ├── run_bench.py       # 内置 3 张递进复杂度地图 + Rosenbrock/Rastrigin 多随机种子对比
│   └── results/           # 自动导出的汇总指标与收敛历史 CSV
├── tests/
│   └── test_algos.py      # pytest 单元测试（零碰撞、起终点一致、稳定收敛、同 seed 可复现）
└── pyproject.toml
```

## 环境要求与安装

- Python >= 3.10，`numpy >= 1.24`（开发测试需 `pytest >= 7.0`）

```bash
pip install -e ".[dev]"
```

## 快速调用示例

### 1. 二维栅格路径规划 (`planning`)

所有规划器共享统一签名 `plan(grid, start, goal, seed)`：
- **`grid`**：二维数组 `(H, W)`，`0` 表示自由栅格，非 `0`（如 `1`）表示障碍物。
- **`start` / `goal`**：`(row, col)` 二维坐标。
- **`seed`**：随机种子（保证完全可复现且不污染全局 RNG）。
- **返回值 `PlanResult`**：支持四元组解包 `(path, length, smoothness, elapsed_time)` 或属性访问：
  - `path`：路径点列表 `list[tuple[float, float]]`
  - `length`：欧氏路径总长度 `float`
  - `smoothness`：累计转折偏角（单位：`rad`，`0.0` 为直线，越小越平滑）
  - `elapsed_time`：规划耗时（单位：`s`）

```python
import numpy as np
from planning import astar, rrt_star

grid = np.zeros((20, 20), dtype=int)
grid[5:15, 10] = 1  # 设置障碍墙

# 统一函数式接口（亦可使用 AStarPlanner() / RRTStarPlanner() 类实例调用 .plan(...)）
path_a, len_a, smooth_a, dt_a = astar.plan(grid, start=(2, 2), goal=(17, 17), seed=42)
res_rrt = rrt_star.plan(grid, start=(2, 2), goal=(17, 17), seed=42)

print(f"A*   : waypoints={len(path_a)}, len={len_a:.3f}, smooth={smooth_a:.3f} rad, time={dt_a*1e3:.2f} ms")
print(f"RRT* : waypoints={len(res_rrt.path)}, len={res_rrt.length:.3f}, smooth={res_rrt.smoothness:.3f} rad")
```

### 2. 通用黑盒优化 (`optimization`)

所有优化器（默认最小化目标函数）共享统一签名 `solve(func, bounds, seed)`：
- **`func`**：目标函数 `Callable[[np.ndarray], float]`。
- **`bounds`**：各维搜索上下界 `[(low_1, high_1), ..., (low_D, high_D)]`。
- **`seed`**：随机种子（同 `seed` 结果逐位一致）。
- **返回值 `OptimizeResult`**：支持三元组解包 `(best_x, best_val, history)` 或属性访问：
  - `best_x`：最优解向量 `np.ndarray`
  - `best_val`：最优目标函数值 `float`
  - `history`：每代全局最优收敛历史 `list[float]`

```python
import numpy as np
from optimization import sa, pso

def rastrigin(x: np.ndarray) -> float:
    return float(10 * len(x) + np.sum(x**2 - 10 * np.cos(2 * np.pi * x)))

bounds = [(-5.12, 5.12), (-5.12, 5.12)]

# 统一函数式接口（亦可使用 SimulatedAnnealing() / ParticleSwarmOptimizer() 类实例调用 .solve(...)）
best_x_sa, best_val_sa, hist_sa = sa.solve(rastrigin, bounds, seed=42)
res_pso = pso.solve(rastrigin, bounds, seed=42)

print(f"SA  : best_val={best_val_sa:.3e}, best_x={best_x_sa}")
print(f"PSO : best_val={res_pso.best_val:.3e}, best_x={res_pso.best_x}, gens={len(res_pso.history)}")
```

## 运行单元测试与多随机种子基准评测

### 运行 `pytest` 单元测试（零警告严格模式）

```bash
pytest -v -W error
```

### 运行多随机种子对比基准并导出 CSV

```bash
python benchmarks/run_bench.py --num-seeds 10 --dim 2 --output-dir benchmarks/results
```

脚本内置 3 张固定测试地图（`map1_sparse_blocks`、`map2_slalom_baffles`、`map3_chamber_labyrinth`）与 2 个经典测试函数（`Rosenbrock`、`Rastrigin`），自动在 `benchmarks/results/` 下生成可直接导入科研绘图工具的标准 CSV：

| 文件名 | 内容说明 |
| :--- | :--- |
| `planning_summary.csv` | 各测试地图下 A* 与 RRT* 的成功率、路径长度、平滑度与耗时均值/标准差汇总 |
| `planning_runs.csv` | 每次随机种子独立运行的规划明细（适合绘制箱线图/小提琴图） |
| `optimization_summary.csv` | Rosenbrock 与 Rastrigin 上 SA 与 PSO 的最优值均值/标准差/中位数、L2 误差与耗时汇总 |
| `optimization_runs.csv` | 每次随机种子独立运行的优化结果与最优解坐标明细 |
| `optimization_convergence.csv` | 按代数聚合的均值/标准差/中位数/极值收敛曲线（适合绘制带误差阴影的收敛图） |
| `optimization_convergence_seeds.csv` | 每个随机种子逐代原始收敛轨迹长表（Tidy Long-Form CSV） |
