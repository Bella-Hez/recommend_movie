import pandas as pd

from movierec.models.als import ALSRecommender


def make_two_groups() -> pd.DataFrame:
    rows = []
    for user in range(1, 11):
        rows += [{"user_id": user, "movie_id": m, "rating": 5.0} for m in range(1, 6)]
    for user in range(11, 21):
        rows += [{"user_id": user, "movie_id": m, "rating": 5.0} for m in range(6, 11)]
    return pd.DataFrame(rows)


def test_fold_in_recommends_same_group():
    model = ALSRecommender(factors=2, iterations=30).fit(make_two_groups())
    recs = model.recommend_from_items([1, 2, 3], k=4)
    assert set(recs[:2]) == {4, 5}
    assert not {1, 2, 3} & set(recs)


def test_fold_in_unknown_movies_falls_back():
    model = ALSRecommender(factors=2).fit(make_two_groups())
    recs = model.recommend_from_items([999999], k=3)
    assert len(recs) == 3
    assert 999999 not in recs
