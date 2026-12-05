import os
from datetime import datetime
from decimal import Decimal

from dotenv import load_dotenv
from sqlalchemy import DateTime, ForeignKey, Integer, Numeric, SmallInteger, String, create_engine
from sqlalchemy.engine import URL
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

load_dotenv()


def get_url() -> URL:
    """.env 값으로 MySQL 접속 주소를 만든다. 비밀번호에 특수문자가 있어도 안전하다."""
    return URL.create(
        "mysql+pymysql",
        username=os.environ["DB_USER"],
        password=os.environ["DB_PASSWORD"],
        host=os.getenv("DB_HOST", "127.0.0.1"),
        port=int(os.getenv("DB_PORT", "3306")),
        database=os.environ["DB_NAME"],
        query={"charset": "utf8mb4"},
    )


engine = create_engine(get_url(), pool_pre_ping=True)


class Base(DeclarativeBase):
    pass


class Movie(Base):
    __tablename__ = "movies"
    movie_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=False)
    title: Mapped[str] = mapped_column(String(255))
    release_year: Mapped[int | None] = mapped_column(SmallInteger)


class Genre(Base):
    __tablename__ = "genres"
    genre_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(50), unique=True)


class MovieGenre(Base):
    __tablename__ = "movie_genres"
    movie_id: Mapped[int] = mapped_column(ForeignKey("movies.movie_id"), primary_key=True)
    genre_id: Mapped[int] = mapped_column(ForeignKey("genres.genre_id"), primary_key=True)


class Rating(Base):
    __tablename__ = "ratings"
    user_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=False)
    movie_id: Mapped[int] = mapped_column(ForeignKey("movies.movie_id"), primary_key=True, index=True)
    rating: Mapped[Decimal] = mapped_column(Numeric(2, 1))
    rated_at: Mapped[datetime] = mapped_column(DateTime)


class MovieLink(Base):
    __tablename__ = "movie_links"
    movie_id: Mapped[int] = mapped_column(ForeignKey("movies.movie_id"), primary_key=True)
    imdb_id: Mapped[str | None] = mapped_column(String(10))
    tmdb_id: Mapped[int | None] = mapped_column(Integer, index=True)
