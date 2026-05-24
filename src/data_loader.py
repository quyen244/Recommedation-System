import os
import pandas as pd

RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed")

_BOOKS_FILE = "BX-Books.csv"
_USERS_FILE = "BX-Users.csv"
_RATINGS_FILE = "BX-Book-Ratings.csv"

# Book-Crossing CSVs use ';' separator and ISO-8859-1 encoding
_CSV_KWARGS = dict(sep=";", encoding="ISO-8859-1", on_bad_lines="skip", low_memory=False)


def load_raw() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load the three raw Book-Crossing CSVs from data/raw/."""
    books = pd.read_csv(os.path.join(RAW_DIR, _BOOKS_FILE), **_CSV_KWARGS)
    users = pd.read_csv(os.path.join(RAW_DIR, _USERS_FILE), **_CSV_KWARGS)
    ratings = pd.read_csv(os.path.join(RAW_DIR, _RATINGS_FILE), **_CSV_KWARGS)
    return users, books, ratings


def clean_books(books: pd.DataFrame) -> pd.DataFrame:
    books = books.copy()
    books = books.rename(columns={
        "ISBN": "isbn",
        "Book-Title": "title",
        "Book-Author": "author",
        "Year-Of-Publication": "year",
        "Publisher": "publisher",
        "Image-URL-S": "image_s",
        "Image-URL-M": "image_m",
        "Image-URL-L": "image_l",
    })

    for col in ["isbn", "title", "author", "publisher"]:
        books[col] = books[col].astype(str).str.strip()

    # Fix year: coerce to numeric, replace invalid (0 or >2025) with NaN
    books["year"] = pd.to_numeric(books["year"], errors="coerce")
    books.loc[(books["year"] == 0) | (books["year"] > 2025), "year"] = pd.NA

    # Drop image URL columns — not needed for modelling
    books = books.drop(columns=["image_s", "image_m", "image_l"], errors="ignore")

    return books.drop_duplicates(subset="isbn").reset_index(drop=True)


def clean_users(users: pd.DataFrame) -> pd.DataFrame:
    users = users.copy()
    users = users.rename(columns={
        "User-ID": "user_id",
        "Location": "location",
        "Age": "age",
    })

    # "NULL" strings and out-of-range ages both become NaN
    users["age"] = pd.to_numeric(users["age"], errors="coerce")
    users.loc[(users["age"] < 5) | (users["age"] > 100), "age"] = pd.NA

    # Extract country as last comma-separated token of location (robust to varying depths)
    users["country"] = (
        users["location"]
        .str.rsplit(",", n=1)
        .str[-1]
        .str.strip()
        .str.lower()
    )

    return users.drop_duplicates(subset="user_id").reset_index(drop=True)


def clean_ratings(ratings: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (explicit_ratings, implicit_ratings).

    Book-Crossing uses 0 for implicit interactions and 1-10 for explicit.
    """
    ratings = ratings.copy()
    ratings = ratings.rename(columns={
        "User-ID": "user_id",
        "ISBN": "isbn",
        "Book-Rating": "rating",
    })

    ratings["user_id"] = pd.to_numeric(ratings["user_id"], errors="coerce")
    ratings["rating"] = pd.to_numeric(ratings["rating"], errors="coerce")
    ratings = ratings.dropna(subset=["user_id", "isbn", "rating"])
    ratings["user_id"] = ratings["user_id"].astype(int)

    explicit = ratings[ratings["rating"] > 0].reset_index(drop=True)
    implicit = ratings[ratings["rating"] == 0].reset_index(drop=True)

    return explicit, implicit


def save_processed(df: pd.DataFrame, name: str, dest: str = PROCESSED_DIR) -> None:
    os.makedirs(dest, exist_ok=True)
    path = os.path.join(dest, f"{name}.csv")
    df.to_csv(path, index=False)


def load_processed(name: str, src: str = PROCESSED_DIR) -> pd.DataFrame:
    path = os.path.join(src, f"{name}.csv")
    return pd.read_csv(path)
