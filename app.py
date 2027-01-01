
import ast
import pandas as pd
import streamlit as st

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# =====================================
# 1. PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="CineMatch - Movie Recommendation",
    page_icon="🎬",
    layout="wide"
)


# =====================================
# 2. PREMIUM CSS DESIGN
# =====================================

st.markdown("""
<style>

.stApp {
    background: linear-gradient(
        135deg,
        #0f172a,
        #1e1b4b,
        #312e81
    );
    color: white;
}

.main .block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3, p, label {
    color: white !important;
}

.hero {
    background: linear-gradient(
        120deg,
        #312e81,
        #581c87,
        #4338ca
    );
    padding: 35px;
    border-radius: 20px;
    text-align: center;
    margin-bottom: 30px;
}

.hero-title {
    font-size: 42px;
    font-weight: bold;
    color: white;
}

.hero-text {
    font-size: 18px;
    color: #ddd6fe;
}

.section-title {
    font-size: 25px;
    font-weight: bold;
    color: white;
    margin-top: 25px;
    margin-bottom: 15px;
}

.movie-card {
    background: rgba(255,255,255,0.09);
    border: 1px solid rgba(255,255,255,0.15);
    border-radius: 15px;
    padding: 20px 12px;
    text-align: center;
    min-height: 150px;
}

.movie-icon {
    font-size: 38px;
    margin-bottom: 12px;
}

.movie-name {
    font-size: 15px;
    font-weight: bold;
    color: white;
    min-height: 40px;
}

.movie-rating {
    color: #facc15;
    font-size: 14px;
    margin-top: 10px;
}

.stButton button {
    background: linear-gradient(
        90deg,
        #7c3aed,
        #2563eb
    );
    color: white;
    border-radius: 12px;
    width: 100%;
    height: 45px;
    font-size: 16px;
    font-weight: bold;
    border: none;
}

.stButton button:hover {
    color: white;
    background: #6d28d9;
}

.stSelectbox label {
    color: white !important;
    font-weight: bold;
}

div[data-testid="stMetric"] {
    background: rgba(255,255,255,0.07);
    padding: 15px;
    border-radius: 12px;
}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# =====================================
# 3. DATA CONVERSION FUNCTIONS
# =====================================

def convert(obj):

    try:

        if not isinstance(obj, str):
            return []

        data = ast.literal_eval(obj)

        return [
            item["name"]
            for item in data
            if isinstance(item, dict)
            and "name" in item
        ]

    except (ValueError, SyntaxError, TypeError):
        return []


def fetch_director(obj):

    try:

        if not isinstance(obj, str):
            return []

        data = ast.literal_eval(obj)

        for item in data:

            if (
                isinstance(item, dict)
                and item.get("job") == "Director"
            ):
                return [item["name"]]

    except (ValueError, SyntaxError, TypeError):
        pass

    return []


def clean_names(names):

    return [
        name.replace(" ", "")
        for name in names
        if isinstance(name, str)
    ]


# =====================================
# 4. LOAD MOVIE DATASET
# =====================================

@st.cache_data
def load_data():

    movies = pd.read_csv("tmdb_5000_movies.csv")

    credits = pd.read_csv("tmdb_5000_credits.csv")

    # Merge datasets using movie ID

    movies = movies.merge(
        credits,
        left_on="id",
        right_on="movie_id",
        how="inner",
        suffixes=("", "_credit")
    )

    movies.columns = movies.columns.str.strip()

    required_columns = [
        "id",
        "title",
        "overview",
        "genres",
        "keywords",
        "cast",
        "crew",
        "vote_average",
        "release_date"
    ]

    for column in required_columns:

        if column not in movies.columns:
            movies[column] = ""

    movies = movies[required_columns].copy()

    # Clean missing values

    movies["title"] = movies["title"].fillna("")

    movies["overview"] = movies["overview"].fillna("")

    movies["genres"] = movies["genres"].fillna("[]")

    movies["keywords"] = movies["keywords"].fillna("[]")

    movies["cast"] = movies["cast"].fillna("[]")

    movies["crew"] = movies["crew"].fillna("[]")

    movies["release_date"] = movies["release_date"].fillna("")

    # Convert genres and keywords

    movies["genres"] = movies["genres"].apply(convert)

    movies["keywords"] = movies["keywords"].apply(convert)

    # Extract top 3 actors

    movies["cast"] = movies["cast"].apply(convert)

    movies["cast"] = movies["cast"].apply(
        lambda x: x[:3]
    )

    # Extract director

    movies["crew"] = movies["crew"].apply(fetch_director)

    # Clean names

    movies["genres"] = movies["genres"].apply(clean_names)

    movies["keywords"] = movies["keywords"].apply(clean_names)

    movies["cast"] = movies["cast"].apply(clean_names)

    movies["crew"] = movies["crew"].apply(clean_names)

    # Convert overview into words

    movies["overview"] = movies["overview"].apply(
        lambda x: x.split()
    )

    # Create tags

    movies["tags"] = (
        movies["overview"]
        + movies["genres"]
        + movies["keywords"]
        + movies["cast"]
        + movies["crew"]
    )

    movies["tags"] = movies["tags"].apply(
        lambda x: " ".join(x)
    )

    # Convert rating into numeric

    movies["vote_average"] = pd.to_numeric(
        movies["vote_average"],
        errors="coerce"
    ).fillna(0)

    # Create final dataframe

    new_df = movies[
        [
            "id",
            "title",
            "tags",
            "vote_average",
            "overview",
            "genres",
            "release_date"
        ]
    ].copy()

    new_df.rename(
        columns={"id": "movie_id"},
        inplace=True
    )

    new_df = new_df.drop_duplicates(
        subset=["title"]
    )

    new_df = new_df.reset_index(drop=True)

    return new_df


# =====================================
# 5. MACHINE LEARNING MODEL
# =====================================

@st.cache_resource
def create_model(tags):

    cv = CountVectorizer(
        max_features=5000,
        stop_words="english"
    )

    vectors = cv.fit_transform(tags)

    similarity = cosine_similarity(vectors)

    return similarity


# =====================================
# 6. MOVIE RECOMMENDATION
# =====================================

def recommend(movie):

    movie_index = new_df[
        new_df["title"] == movie
    ].index[0]

    distances = list(
        enumerate(similarity[movie_index])
    )

    movies_list = sorted(
        distances,
        reverse=True,
        key=lambda x: x[1]
    )[1:6]

    return movies_list


# =====================================
# 7. DISPLAY MOVIE CARD
# =====================================

def display_movie_card(movie):

    with st.container(border=True):

        st.markdown(
            "<div style='text-align:center; font-size:38px;'>🎬</div>",
            unsafe_allow_html=True
        )

        st.markdown(
            f"**{movie['title']}**"
        )

        st.markdown(
            f"<span style='color:#facc15;'>⭐ {movie['vote_average']:.1f}/10</span>",
            unsafe_allow_html=True
        )


# =====================================
# 8. LOAD PROJECT
# =====================================

try:

    new_df = load_data()

    if new_df.empty:
        st.error("No movies found in the dataset.")
        st.stop()

    similarity = create_model(
        new_df["tags"].tolist()
    )

except FileNotFoundError:

    st.error(
        "CSV files not found! Keep both dataset files "
        "in the same folder as app.py."
    )

    st.stop()

except ValueError as e:

    st.error(f"Unable to create recommendation model: {e}")

    st.stop()

except Exception as e:

    st.error(f"Error: {e}")

    st.stop()


# =====================================
# 9. HERO SECTION
# =====================================

st.markdown(
    """
    <div class="hero">
        <div class="hero-title">🎬 CineMatch</div>
        <div class="hero-text">
            Discover movies you'll love.
        </div>
        <div class="hero-text">
            Find your next favourite movie!
        </div>
    </div>
    """,
    unsafe_allow_html=True
)


# =====================================
# 10. DATASET INFORMATION
# =====================================

st.markdown(
    '<div class="section-title">📊 Movie Statistics</div>',
    unsafe_allow_html=True
)

total_movies = len(new_df)

average_rating = new_df["vote_average"].mean()

col1, col2 = st.columns(2)

with col1:

    st.metric(
        "🎬 Total Movies",
        total_movies
    )

with col2:

    st.metric(
        "⭐ Average Rating",
        f"{average_rating:.1f}/10"
    )


# =====================================
# 11. POPULAR MOVIES
# =====================================

st.markdown(
    '<div class="section-title">🔥 Popular Movies</div>',
    unsafe_allow_html=True
)

popular_movies = new_df.sort_values(
    by="vote_average",
    ascending=False
).head(6)

gallery = st.columns(6)

for col, (_, movie) in zip(
    gallery,
    popular_movies.iterrows()
):

    with col:
        display_movie_card(movie)


# =====================================
# 12. MOVIE SEARCH
# =====================================

st.markdown(
    '<div class="section-title">🔍 Find Your Movie</div>',
    unsafe_allow_html=True
)

selected_movie = st.selectbox(
    "Search or select a movie",
    [""] + new_df["title"].tolist()
)


# =====================================
# 13. SELECTED MOVIE DETAILS
# =====================================

if selected_movie:

    selected_details = new_df[
        new_df["title"] == selected_movie
    ].iloc[0]

    st.markdown(
        '<div class="section-title">🎥 Selected Movie</div>',
        unsafe_allow_html=True
    )

    st.subheader(selected_details["title"])

    st.write(
        f"⭐ Rating: "
        f"{selected_details['vote_average']:.1f}/10"
    )

    st.write(
        "**Story:**",
        " ".join(selected_details["overview"])
    )

    st.write(
        "**Genres:**",
        ", ".join(selected_details["genres"])
    )

    st.write(
        "**Release Date:**",
        selected_details["release_date"]
    )


    # =================================
    # 14. RECOMMENDED MOVIES
    # =================================

    st.markdown(
        '<div class="section-title">'
        '✨ Recommended Movies For You'
        '</div>',
        unsafe_allow_html=True
    )

    recommendations = recommend(selected_movie)

    cols = st.columns(5)

    for col, (index, score) in zip(
        cols,
        recommendations
    ):

        movie = new_df.iloc[index]

        with col:

            display_movie_card(movie)

            with st.expander("Movie Details"):

                st.write(
                    "**Story:**",
                    " ".join(movie["overview"])
                )

                st.write(
                    "**Genres:**",
                    ", ".join(movie["genres"])
                )

                st.write(
                    "**Release Date:**",
                    movie["release_date"]
                )

                st.write(
                    f"**Similarity:** {score * 100:.1f}%"
                )


# =====================================
# 15. FOOTER
# =====================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:#c4b5fd;">
        <h3>🎬 CineMatch - Movie Recommendation System</h3>
        <p>Built using Python | Streamlit | Machine Learning</p>
        <p>Discover. Explore. Enjoy Movies!</p>
    </div>
    """,
    unsafe_allow_html=True
)
