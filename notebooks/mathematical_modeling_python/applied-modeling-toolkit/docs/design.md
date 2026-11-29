# Design and verification

## Thin abstraction

このパッケージはNumPy/SciPy/SymPyを置き換えません。モデル化で何度も現れる次の定型処理だけをまとめます。

- 入力形状と数学的条件の検証
- 最大化と最小化の符号変換
- 名前付きdecision/state/constraintの結果表示
- 局所感度と相対感度
- solver outputの統一
- seedを明示した再現可能な乱数
- 解析解や保存則を用いたverification

solverの全オプションを独自DSLへ閉じ込めず、高度な制約やsolver-specific optionsはSciPyへそのまま渡せる設計です。

## Shape conventions

- 状態ベクトル: `(n_state,)`
- 時系列状態: `(n_time, n_state)`
- 粒子位置: `(n_time, n_particles)`
- Markov遷移行列: row-stochastic、`P[i, j] = Pr(next=j | current=i)`
- CTMC generator: off-diagonal非負、row sum zero
- 回帰predictor: `(n_observations, n_features)`

## Randomness

乱数を使う関数は `seed: int | numpy.random.Generator | None` を受け取ります。既存Generatorを渡すと同じ乱数streamを複数処理で共有でき、common-random-number感度比較にも使えます。グローバル `numpy.random` stateは変更しません。

## Numerical verification

### Optimization

- Newton法はresidualとiterate historyを返す。
- global-then-localは粗い全体探索後に局所solverを使う。
- LP resultはslack、binding flag、shadow priceを返す。
- branch-and-boundはLP relaxation boundで枝刈りする。

### Dynamics

- 平衡点は残差normを返す。
- 連続安定性は固有値実部、離散安定性はspectral radiusを使用する。
- Euler/RK4は同じ`SimulationResult`を返し、刻み幅比較ができる。

### Probability and simulation

- Monte Carloは標本分散、標準誤差、t区間を返す。
- 解析的伝播が可能な有限状態モデルは、乱数を使わず行列で解ける。
- first-passageは最大ステップを必須にして無限loopを防ぐ。

### Diffusion

- 古典粒子追跡は増分の平均 `v dt`、分散 `D dt` を明示する。
- periodic FFT solverは質量保存とFourier modeの減衰で検証する。
- 分数拡散は `exp(-D |k|^alpha t)` のFourier multiplierを用いる。

## Limits

- 非線形制約最適化の大域最適性は保証しない。
- 非双曲平衡点は固有値だけでは判定できない。
- box-counting dimensionは有限点群・有限scaleに依存する推定値である。
- OLS/ARは誤差構造の仮定を自動的に正当化しない。
- fractional stable lawsには複数のparameterizationが存在する。
