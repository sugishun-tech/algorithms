# Method mapping to the source book

この表は、原著の章・節で反復される処理を、どのモジュールへ一般化したかを示します。原著の文章や図を転載する表ではありません。

| Chapter / section | 抽象化した処理 | 主なモジュール |
|---|---|---|
| 1.1 Five-step method | 変数、単位、仮定、目的、方法、定式化、解、平文結論の記録 | `workflow` |
| 1.2 Sensitivity analysis | 中央差分、相対感度・弾力性、parameter sweep | `sensitivity` |
| 1.3 Sensitivity and robustness | scenario envelope、regret、仮定の監査記録 | `sensitivity`, `workflow` |
| 2.1 Unconstrained optimization | 勾配、Hessian、臨界点、局所分類、数値最適化 | `symbolic`, `optimization.multivariate` |
| 2.2 Lagrange multipliers | Lagrangian構築、連立方程式、一般制約付きSciPy最適化 | `symbolic`, `optimization.multivariate` |
| 2.3 Shadow prices | LP marginalの符号統一、binding/slack report | `optimization.linear` |
| 3.1 One-variable computational optimization | global grid、Brent、scalar Newton、収束履歴 | `optimization.scalar`, `optimization.root` |
| 3.2 Multivariable computational optimization | random search、Newton system、global-then-local | `optimization.multivariate`, `optimization.root` |
| 3.3 Linear programming | LP、slack、dual/shadow price、transportation | `optimization.linear`, `optimization.transport` |
| 3.4 Discrete optimization | MILP、binary/integer variables、LP relaxation、branch-and-bound | `optimization.integer` |
| 4.1 Steady state analysis | 平衡方程式、複数初期推定からの平衡点探索 | `dynamics.systems` |
| 4.2 Dynamical systems | state space、vector field、ODE trajectory | `dynamics.systems`, `dynamics.phase` |
| 4.3 Discrete-time dynamical systems | iteration function、fixed point、difference equation simulation | `dynamics.systems`, `dynamics.simulation` |
| 5.1 Continuous eigenvalue methods | Jacobian、spectral abscissa、局所安定性 | `dynamics.stability` |
| 5.2 Discrete eigenvalue methods | spectral radius、単位円判定 | `dynamics.stability` |
| 5.3 Phase portraits | vector-field grid、nullcline component data、trajectory data | `dynamics.phase`, `plotting` |
| 6.1 Discrete simulation | 反復更新、状態履歴、時間刻み | `dynamics.simulation` |
| 6.2 Continuous-time simulation | ODEを時間格子で評価、adaptive solver | `dynamics.simulation` |
| 6.3 Euler method | Euler、RK4、刻み幅収束比較 | `dynamics.simulation` |
| 6.4 Chaos and fractals | 反復写像、period-doubling用データ、Lyapunov指数、box dimension | `dynamics.chaos` |
| 7.1 Discrete probability | 有限分布、期待値、分散、畳み込み、条件付き確率 | `probability.distributions` |
| 7.2 Continuous probability | 密度の数値moment、逆関数法、指数待ち時間、Poisson process | `probability.distributions` |
| 7.3 Statistics | LLN path、CLT experiment、confidence interval、bootstrap | `probability.statistics` |
| 7.4 Diffusion | Gaussian point source、Fick flux、finite difference、Fourier solution | `pde.diffusion` |
| 8.1 Markov chains | n-step transition、steady state、ergodicity、absorption、hitting | `stochastic.markov` |
| 8.2 Markov processes | generator、matrix exponential、Gillespie-style path | `stochastic.markov` |
| 8.3 Linear regression | OLS、R²、residual s、diagnostics、prediction interval | `stochastic.regression` |
| 8.4 Time series | covariance、ACF、AR(p)、multiple regression、order selection | `stochastic.timeseries` |
| 9.1 Monte Carlo | estimate、SE、CI、replications、precision stopping、sensitivity coupling | `simulation.monte_carlo` |
| 9.2 Markov property | state-based simulation、first passage | `simulation.monte_carlo`, `stochastic.markov` |
| 9.3 Analytic simulation | exact probability propagation、backward recursion、binomial mixture | `simulation.analytic` |
| 9.4 Particle tracking | Gaussian increments、variable drift/dispersion、histogram、interval mass | `pde.diffusion` |
| 9.5 Fractional diffusion | GL weights、fractional Laplacian、stable density/motion、power-law particles | `pde.fractional` |

## 意図的に一般化した点

- 書籍中の個別事例は、目的関数、状態方程式、遷移行列、費用行列、密度関数などを引数に受け取るAPIへ変換しています。
- 原著の擬似コードをそのまま転記せず、配列形状検証、収束判定、例外、結果オブジェクト、固定seed、テストを備えた独自実装にしています。
- 原著が教育上単純な方法を扱う箇所では、その方法を残しつつ、SciPyの実務的なsolverへの入口も用意しています。
