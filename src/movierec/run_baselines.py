"""기준선 모델을 채점해 결과표를 만든다.

실행: uv run python -m movierec.run_baselines
결과: reports/baselines.csv
"""
from pathlib import Path

import pandas as pd

from movierec.metrics import evaluate, relevant_items
from movierec.models.baselines import ItemKNN, Popularity

SPLIT = Path("data/processed/ratings_split.csv")
OUT = Path("reports/baselines.csv")
MODELS = {"인기순": Popularity, "아이템 kNN": ItemKNN}


def score(model_cls, train: pd.DataFrame, df: pd.DataFrame, target: str, n_items: int) -> dict:
    model = model_cls().fit(train)
    relevant = relevant_items(df, split=target)
    recs = {user: model.recommend(user, 10) for user in relevant}
    return evaluate(recs, relevant, n_items)


def main() -> None:
    df = pd.read_csv(SPLIT, parse_dates=["rated_at"])
    n_items = df["movie_id"].nunique()
    train = df[df["split"] == "train"]
    train_valid = df[df["split"].isin(["train", "valid"])]

    rows = []
    for name, model_cls in MODELS.items():
        rows.append({"model": name, "stage": "valid", **score(model_cls, train, df, "valid", n_items)})
        rows.append({"model": name, "stage": "test", **score(model_cls, train_valid, df, "test", n_items)})

    table = pd.DataFrame(rows)
    print(table.round(4).to_string(index=False))
    OUT.parent.mkdir(exist_ok=True)
    table.to_csv(OUT, index=False)


if __name__ == "__main__":
    main()
