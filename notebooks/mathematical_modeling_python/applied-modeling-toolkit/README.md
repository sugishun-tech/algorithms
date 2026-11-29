# Applied Modeling Toolkit

[![CI](https://github.com/sugishun-tech/applied-modeling-toolkit/actions/workflows/ci.yml/badge.svg)](https://github.com/sugishun-tech/applied-modeling-toolkit/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

数理モデルで何度も書く処理を、NumPy、SciPy、pandas、SymPy、Matplotlibの上に薄く整理したPythonライブラリです。

対象は、Mark M. Meerschaert, *Mathematical Modeling*, Fourth Edition（Academic Press, 2013）が扱う主要な方法群です。すなわち、最適化、感度分析と頑健性、連続・離散動的システム、確率モデル、Markovモデル、回帰と時系列、Monte Carlo、粒子追跡、古典・分数拡散を、個別の物語問題から切り離して再利用可能なAPIにしています。

本そのものをPythonへ転記したものではありません。原著PDF、本文、図、演習文、解答集は含みません。コード、説明、テスト、例は独自に作成しています。同種の計算を案件ごとに再実装せず、検証済みの共通処理として利用するためのプロジェクトです。

## 何が入っているか

| 分野 | 主なAPI |
|---|---|
| モデリング手順 | `FiveStepStudy`, `Variable`, `Assumption` |
| 記号計算 | 勾配、Hessian、Jacobian、臨界点、Lagrange方程式、相対感度 |
| 感度・頑健性 | 局所感度、弾力性、感度行列、パラメータ走査、頑健性包絡、後悔値 |
| 数値解法 | 1変数・多変数Newton法、数値Jacobian、収束履歴 |
| 最適化 | 1変数最適化、ランダム探索、global-then-local、制約付き最適化 |
| LP / MILP | 線形計画、shadow price、輸送問題、整数・二値計画、branch-and-bound |
| 動的システム | 平衡点、連続・離散システム、Jacobian、固有値安定性、phase data |
| 数値積分 | Euler法、古典4次Runge-Kutta、`solve_ivp`、刻み幅収束比較 |
| カオス・フラクタル | 反復写像、分岐データ、Lyapunov指数、軌道分離、box-counting次元 |
| 確率 | 有限離散分布、期待値・分散、Bayes更新、逆関数法、Poisson到着 |
| 統計 | LLN/CLT実験、平均・比率区間、bootstrap、経験分布 |
| 確率過程 | Markov連鎖、吸収解析、到達確率、初到達時間、連続時間Markov連鎖 |
| 回帰・時系列 | OLS、診断量、予測区間、逐次平方和、ACF、AR(p)、次数選択、予測 |
| 確率シミュレーション | Monte Carlo、精度停止、共通乱数、対称変量、control variate、first passage |
| 解析的シミュレーション | 確率質量伝播、吸収イベント、有限期間報酬、後ろ向き動的計画 |
| PDE・粒子追跡 | Gaussian点源、Fick flux、差分法、FFT解法、粒子追跡、区間質量 |
| 分数計算 | Grünwald–Letnikov重み・微分、分数Laplacian、安定Lévy運動、分数拡散 |

完全な章対応表は [`docs/book_mapping.md`](docs/book_mapping.md) にあります。

## インストール

Python 3.10以上を想定しています。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e .
```

開発、Notebook、ドキュメントを含める場合:

```bash
python -m pip install -e '.[dev,notebook,docs]'
```

Condaなら:

```bash
conda env create -f environment.yml
conda activate applied-modeling
```

## 60秒クイックスタート

### 1. 五段階のモデリング記録

```python
from applied_modeling import Assumption, FiveStepStudy, Variable
from applied_modeling.optimization import global_scalar_optimize

study = FiveStepStudy(
    question="保守費を含めた総費用が最小になる交換時点はいつか",
    variables=[Variable("t", "year", "交換までの期間")],
    assumptions=[Assumption("故障費は期間の二乗で増える", "failure_scale", 4.0)],
    objective="総費用を最小化する",
)

study.select("bounded one-variable optimization")
study.formulate(lambda t: 120 / t + 4 * t**2)
study.solve(lambda f: global_scalar_optimize(f, (0.25, 20)))
study.conclude(
    lambda result: f"交換時点は約 {result.x[0]:.2f} 年、最小費用は {result.objective:.2f}。"
)

print(study.to_markdown())
```

「質問」「数学モデル」「数値結果」「平文の結論」を別々に保持し、計算結果と前提条件の対応を後から監査できるようにします。

### 2. 最適化と感度分析

```python
from applied_modeling.optimization import global_scalar_optimize
from applied_modeling.sensitivity import local_sensitivity, parameter_sweep


def optimal_decision(price, holding_cost):
    objective = lambda x: price * (x - 8.0) ** 2 + holding_cost * x
    result = global_scalar_optimize(objective, (0.0, 20.0))
    return result.x[0]

baseline = {"price": 2.0, "holding_cost": 1.0}
sensitivity = local_sensitivity(optimal_decision, baseline, "holding_cost")
sweep = parameter_sweep(
    optimal_decision,
    {"holding_cost": [0.5, 1.0, 1.5, 2.0]},
    fixed={"price": 2.0},
    output_names=["optimal_x"],
)
```

### 3. 線形計画とshadow price

```python
from applied_modeling.optimization import LinearProgram

model = LinearProgram(
    objective=[400, 200, 250],
    A_ub=[
        [3.0, 1.0, 1.5],
        [0.8, 0.2, 0.3],
        [1.0, 1.0, 1.0],
    ],
    b_ub=[1000, 300, 625],
    maximize=True,
    variable_names=["crop_a", "crop_b", "crop_c"],
    inequality_names=["water", "labor", "land"],
)

result = model.solve()
print(result.decisions)
print(result.inequality_report[["slack", "shadow_price", "binding"]])
```

`shadow_price` は、報告される目的値を制約右辺で微分した符号に統一しています。これにより、最大化問題と最小化問題で同じ解釈を使えます。

### 4. 連続動的システムと局所安定性

```python
import numpy as np
from applied_modeling.dynamics import ContinuousSystem


def logistic_rhs(t, state):
    population = state[0]
    return np.array([0.8 * population * (1 - population / 1000)])

system = ContinuousSystem(logistic_rhs, dimension=1, state_names=["population"])
equilibrium = system.equilibrium([900])
trajectory = system.simulate(
    [20],
    (0, 20),
    t_eval=np.linspace(0, 20, 201),
)

print(equilibrium.point)
print(equilibrium.stability.classification)
print(trajectory.to_frame().tail())
```

`ContinuousSystem` は平衡点探索、数値Jacobian、連続時間の固有値判定、Euler/RK4/`solve_ivp`を同じ状態表現で扱います。`DiscreteSystem` は反復関数の固定点と単位円による安定性判定を提供します。

### 5. Markov連鎖

```python
from applied_modeling.stochastic import MarkovChain

chain = MarkovChain(
    [[0.8, 0.2], [0.1, 0.9]],
    state_names=["normal", "busy"],
)

print(chain.stationary_distribution())
print(chain.is_ergodic())
print(chain.trajectory_of_distributions([1.0, 0.0], steps=20).tail())
```

吸収連鎖については基本行列、吸収確率、吸収までの期待ステップ数を返します。一般の目標集合に対する到達確率と平均初到達時間も計算できます。

### 6. 回帰とARモデル

```python
import numpy as np
from applied_modeling.stochastic import fit_ar, fit_linear_regression

x = np.arange(50.0)
y = 5.0 + 0.2 * x + np.random.default_rng(0).normal(scale=0.5, size=x.size)

regression = fit_linear_regression(x, y, feature_names=["time"])
print(regression.summary_frame())
print(regression.predict([[60.0]], interval="prediction"))

ar = fit_ar(y, order=1, include_trend=True)
print(ar.forecast(steps=5, simulations=2000, seed=0))
```

OLSは係数、標準誤差、t値、p値、R²、調整済みR²、残差標準偏差、leverage、標準化残差、Cook距離、平均・新観測の区間を返します。

### 7. Monte Carloと解析的伝播

```python
from applied_modeling.simulation import (
    estimate_probability,
    event_probability_by_absorption,
)

estimate = estimate_probability(
    lambda rng, n: rng.random((n, 7)).sum(axis=1) > 4.0,
    samples=100_000,
    seed=0,
)
print(estimate)

probability = event_probability_by_absorption(
    initial_distribution=[1, 0, 0],
    transition_matrix=[
        [0.5, 0.5, 0.0],
        [0.0, 0.5, 0.5],
        [0.0, 0.0, 1.0],
    ],
    event_states=[2],
    horizon=10,
)
print(probability)
```

Monte Carloと、有限状態の確率質量を厳密に伝播する解析的方法を別APIにしています。状態空間が小さい場合は解析的方法、複雑なモデルではMonte Carloというように使い分けられます。

### 8. 古典拡散と粒子追跡

```python
import numpy as np
from applied_modeling.pde import gaussian_point_source, particle_tracking

x = np.linspace(-20, 20, 1000)
density = gaussian_point_source(
    x,
    time=3.0,
    variance_rate=2.0,
    drift=1.5,
)

particles = particle_tracking(
    np.linspace(0, 3, 301),
    particles=50_000,
    drift=1.5,
    variance_rate=2.0,
    seed=0,
)
```

このパッケージの `variance_rate=D` は、分散が `D t` になる規約です。したがって対応する定数係数PDEの二階微分係数は `D/2` です。係数規約の違いを避けるため、APIでは `variance_rate` という名称を使っています。

## パッケージ構成

```text
src/applied_modeling/
├── workflow.py                 # 五段階ワークフロー
├── symbolic.py                 # SymPy共通処理
├── sensitivity.py              # 感度・頑健性
├── optimization/
│   ├── root.py                 # Newton法
│   ├── scalar.py               # 1変数最適化
│   ├── multivariate.py         # 多変数・global/local探索
│   ├── linear.py               # LPとshadow price
│   ├── integer.py              # MILPとbranch-and-bound
│   └── transport.py            # 輸送問題
├── dynamics/
│   ├── systems.py              # 連続・離散システム
│   ├── stability.py            # 固有値安定性
│   ├── simulation.py           # Euler/RK4/solve_ivp
│   ├── phase.py                # vector field/nullcline data
│   └── chaos.py                # 分岐・Lyapunov・fractal
├── probability/
│   ├── distributions.py        # 離散/連続確率の基本処理
│   └── statistics.py           # LLN/CLT/区間/bootstrap
├── stochastic/
│   ├── markov.py               # DTMC/CTMC
│   ├── regression.py           # OLSと診断
│   └── timeseries.py           # ACF/AR(p)/予測
├── simulation/
│   ├── monte_carlo.py          # MC・分散削減・first passage
│   └── analytic.py             # 有限状態の解析的伝播
├── pde/
│   ├── diffusion.py            # 古典拡散・差分・FFT・粒子
│   └── fractional.py           # 分数微分・安定過程
└── plotting.py                 # Matplotlib補助
```

## 実行と検証

```bash
python -m pytest -q
python scripts/run_examples.py
python scripts/execute_notebook.py
python -m applied_modeling doctor
```

または:

```bash
make test
make examples
make notebook
make doctor
```

テストは、解析解、保存則、固有値条件、LP/MILPの既知解、Markov定常分布、回帰係数、Monte Carloの許容誤差、分数LaplacianのFourier固有関数などを使って検証します。乱数を使うテストは局所的な `numpy.random.Generator` と固定seedを使い、グローバル乱数状態を汚しません。

実際に実行した検証内容と環境は [`VERIFICATION.md`](VERIFICATION.md) に記録しています。

## Notebook

[`notebooks/quick_tour.ipynb`](notebooks/quick_tour.ipynb) は主要APIを横断する実行済みNotebookです。KaggleへリポジトリをDatasetとして登録する場合も、インターネットなしで実行できます。

ローカルでは:

```bash
jupyter lab notebooks/quick_tour.ipynb
```

## GitHub / CI

``.github/workflows/ci.yml` はPython 3.10、3.12、3.13で次を実行します。

1. editable install
2. 全pytest
3. 全example script
4. quick-tour Notebookの再実行
5. CLI診断

さらに、宣言した最小依存バージョンを固定したPython 3.10ジョブと、wheel/sdistを生成してwheelからCLIを起動するpackage-buildジョブを定義しています。公開前に、Python本体、依存バージョン、配布物の三方向から壊れ方を検出する構成です。

## 数値上の注意

- Newton法は局所法です。`global_scalar_optimize` と `global_then_local` は、先に全体を粗く探索して初期値を決めます。
- 平衡点の固有値判定は局所判定です。非線形系の大域挙動までは保証しません。
- Euler法は刻み幅に敏感です。`convergence_study` で刻み幅依存性を確認してください。
- LPのshadow priceは、現在の基底または活性制約構造が保たれる局所範囲で解釈します。
- 整数計画の目的値は制約変更に対して滑らかでないため、連続LPのshadow priceをそのまま流用できません。
- AR予測区間は、残差を正規分布として再帰シミュレーションした近似です。
- `stable_density` はSciPyの安定分布パラメータ化を使用します。別文献の尺度・歪度規約と比較する際は変換を確認してください。
- 差分PDEソルバーは教育・試作向けです。大規模・高次元・複雑境界では専用PDEライブラリを使うべきです。

## プロジェクトの範囲

このライブラリが抽象化するのは、本で反復して現れる計算・解析パターンです。各章に登場するすべての業界固有ストーリー、全演習の完成モデル、全データセットを収録するものではありません。たとえば「輸送問題」は一般の費用行列・供給・需要として実装し、特定の土砂運搬表は埋め込んでいません。このため、個別問題の解答集ではなく、再利用可能な計算基盤として構成しています。

## ライセンス

このリポジトリの独自コードと文書はMIT Licenseです。

```text
Copyright (c) 2026 sugishun-tech
```

原著および出版社の権利については [`NOTICE.md`](NOTICE.md) を参照してください。
