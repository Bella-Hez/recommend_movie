"""fold-in 체험: 좋아하는 영화 3편을 고르면 추천 10편을 보여 준다.

실행: uv run python -m movierec.demo_foldin
"""
import pandas as pd

from movierec.data import load_split
from movierec.db import engine
from movierec.models.als import ALSRecommender

SEED_SETS = {
    "픽사 애니메이션": [1, 4886, 6377],        # 토이 스토리, 몬스터 주식회사, 니모를 찾아서
    "SF·반전 영화": [2571, 2959, 79132],      # 매트릭스, 파이트 클럽, 인셉션
    "갱스터 영화": [858, 1213, 296],          # 대부, 좋은 친구들, 펄프 픽션
    "해리 포터": [4896, 5816, 8368],          # 마법사의 돌, 비밀의 방, 아즈카반의 죄수
}


def main() -> None:
    titles = pd.read_sql("SELECT movie_id, title FROM movies", engine).set_index("movie_id")["title"]
    df = load_split()
    model = ALSRecommender().fit(df)          # 서비스용: 데이터 전체로 학습

    for name, seeds in SEED_SETS.items():
        print(f"\n[{name}] 고른 영화: " + ", ".join(titles[m] for m in seeds))
        for rank, movie_id in enumerate(model.recommend_from_items(seeds, k=10), start=1):
            print(f"  {rank:2d}. {titles[movie_id]}")


if __name__ == "__main__":
    main()
