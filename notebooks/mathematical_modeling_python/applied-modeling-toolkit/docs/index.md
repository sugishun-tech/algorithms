# Applied Modeling Toolkit

Applied Modeling Toolkitは、応用数学の定番処理をscientific Python上で再利用可能にするライブラリです。

中心となる設計は次の4点です。

1. 問い、仮定、数学モデル、数値解、平文の結論を分離する。
2. 乱数、刻み幅、許容誤差、境界条件を暗黙にしない。
3. SciPyやSymPyの機能を隠すのではなく、モデル化で繰り返す定型処理だけを薄く統一する。
4. 解析解、保存則、収束、感度分析で数値結果を検証する。

## 最小例

```python
from applied_modeling.optimization import global_scalar_optimize

result = global_scalar_optimize(
    lambda x: (x - 3.0) ** 2 + 2.0,
    bounds=(-10.0, 10.0),
)

print(result.x[0])
print(result.objective)
```

詳しい導入はリポジトリ直下の `README.md`、章対応は `book_mapping.md` を参照してください。
