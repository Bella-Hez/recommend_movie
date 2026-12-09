"""ALS 결과가 운인지 확인한다: 설정은 고정하고 시드(난수)만 바꿔 여러 번 돌린다.

실행: uv run python -m movierec.check_als_seeds
"""
import pandas as pd

from movierec.data import load_split
from movierec.metrics import evaluate, relevant_items
from movierec.models.als import ALSRecommender

BEST = {"factors": 64, "regularization": 0.01, "alpha": 1.0}
SEEDS = [0, 1, 2, 3, 4]


def recall(model, df, target, n_items):
    relevant = relevant_items(df, split=target)
    recs = {user: model.recommend(user, 10) for user in relevant}
    return evaluate(recs, relevant, n_items)["recall@10"]


def main() -> None:
    df = load_split()
    n_items = df["movie_id"].nunique()
    train = df[df["split"] == "train"]
    train_valid = df[df["split"].isin(["train", "valid"])]

    rows = []
    for seed in SEEDS:
        valid = recall(ALSRecommender(**BEST, seed=seed).fit(train), df, "valid", n_items)
        test = recall(ALSRecommender(**BEST, seed=seed).fit(train_valid), df, "test", n_items)
        rows.append({"seed": seed, "valid": valid, "test": test})
        print(f"seed={seed}  valid={valid:.4f}  test={test:.4f}")

    table = pd.DataFrame(rows)
    print(f"\nvalid 평균 {table['valid'].mean():.4f} ± {table['valid'].std():.4f}")
    print(f"test  평균 {table['test'].mean():.4f} ± {table['test'].std():.4f}")
    print("비교: 아이템 kNN  valid 0.1307 / test 0.1177")
    table.to_csv("reports/als_seeds.csv", index=False)


if __name__ == "__main__":
    main()
