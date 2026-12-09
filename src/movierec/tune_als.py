"""ALS 설정을 검증셋으로 고르고, 고른 설정으로 테스트 점수를 낸다.

실행: uv run python -m movierec.tune_als
결과: reports/als_tuning.csv (검증 점수 전체), reports/als.csv (최종 점수)
"""
from itertools import product
from pathlib import Path

import pandas as pd

from movierec.data import load_split
from movierec.metrics import evaluate, relevant_items
from movierec.models.als import ALSRecommender

GRID = {
    "factors": [32, 64, 128],
    "regularization": [0.01, 0.1],
    "alpha": [1.0, 10.0, 40.0],
}
REPORTS = Path("reports")


def score(params: dict, train: pd.DataFrame, df: pd.DataFrame, target: str, n_items: int) -> dict:
    model = ALSRecommender(**params).fit(train)
    relevant = relevant_items(df, split=target)
    recs = {user: model.recommend(user, 10) for user in relevant}
    return evaluate(recs, relevant, n_items)


def main() -> None:
    df = load_split()
    n_items = df["movie_id"].nunique()
    train = df[df["split"] == "train"]
    train_valid = df[df["split"].isin(["train", "valid"])]

    rows = []
    for values in product(*GRID.values()):
        params = dict(zip(GRID.keys(), values))
        result = score(params, train, df, "valid", n_items)
        rows.append({**params, **result})
        print(params, f"recall@10={result['recall@10']:.4f}")

    tuning = pd.DataFrame(rows).sort_values("recall@10", ascending=False)
    REPORTS.mkdir(exist_ok=True)
    tuning.to_csv(REPORTS / "als_tuning.csv", index=False)

    best = tuning.iloc[0][list(GRID.keys())].to_dict()
    best["factors"] = int(best["factors"])
    print("\n가장 좋은 설정:", best)

    final = [
        {"model": "ALS", "stage": "valid", **tuning.iloc[0][["recall@10", "ndcg@10", "coverage", "n_users"]].to_dict()},
        {"model": "ALS", "stage": "test", **score(best, train_valid, df, "test", n_items)},
    ]
    table = pd.concat([pd.read_csv(REPORTS / "baselines.csv"), pd.DataFrame(final)], ignore_index=True)
    print(table.round(4).to_string(index=False))
    pd.DataFrame(final).to_csv(REPORTS / "als.csv", index=False)


if __name__ == "__main__":
    main()
