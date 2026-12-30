"""영화 추천 데모 화면 (Streamlit).

실행: API 서버를 먼저 켠 뒤, 다른 터미널에서
      uv run streamlit run app/streamlit_app.py
"""
import os
import requests
import streamlit as st

API = os.getenv("API_URL",  "http://127.0.0.1:8000")

st.set_page_config(page_title="영화 추천", page_icon="🎬")
st.title("🎬 영화 추천")
st.caption("좋아하는 영화를 골라 주세요. 3편 정도 고르면 취향을 더 잘 알아요.")


@st.cache_data
def load_movies() -> list[dict]:
    res = requests.get(f"{API}/movies", timeout=10)
    res.raise_for_status()
    return res.json()


def label(movie: dict) -> str:
    year = movie["release_year"]
    return f"{movie['title']} ({year})" if year else movie["title"]


try:
    movies = load_movies()
except requests.RequestException:
    st.error("추천 API에 연결할 수 없어요. 다른 터미널에서 `uv run uvicorn movierec.api:app`으로 API를 먼저 켜 주세요.")
    st.stop()

by_id = {m["movie_id"]: m for m in movies}


# 높이를 고정한다. 선택 상자가 줄어들면 아래 버튼이 움직여 첫 클릭이 빗나간다.
with st.container(height=220, border=False):
    picked = st.multiselect(
        "좋아하는 영화",
        options=list(by_id),
        format_func=lambda movie_id: label(by_id[movie_id]),
        placeholder="영어 제목으로 검색 (예: Toy Story)",
    )
k = st.slider("추천 개수", min_value=5, max_value=20, value=10)

if st.button("추천 받기", type="primary", disabled=not picked):
    res = requests.post(f"{API}/recommend", json={"movie_ids": picked, "k": k}, timeout=10)
    if res.ok:
        st.subheader("이런 영화는 어때요?")
        for rank, movie in enumerate(res.json()["recommendations"], start=1):
            st.write(f"{rank}. {label(movie)}")
    else:
        st.error(f"추천 중 문제가 생겼어요 (HTTP {res.status_code}).")
