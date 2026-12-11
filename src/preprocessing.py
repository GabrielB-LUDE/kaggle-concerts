import pandas as pd

# Columns that are IDs, raw text, raw dates, coordinates or the target:
# they are NOT given to the model (the useful information has been turned into features).
DROP_COLUMNS = ["row_id", "user_id", "music_app_user_id", "artist_name", "genres", "concert_at",
                "sale_opened_at", "prediction_at", "travel_search_arrival", "buy", "app_status",
                "home_lat", "home_lon", "venue_lat", "venue_lon"]

# Text columns treated as categories.
CATEGORICAL = ["education", "home_city", "stated_favourite_genre", "concert_id", "artist_id",
               "venue_city", "travel_search_city"]

# Prefixes of the columns built from the listening JSON.
MUSIC_PREFIXES = ("u_", "a_", "g_", "app_")


def feature_columns(df, music=True):
    """List of the columns used as model inputs.
    music=False removes every listening feature (to measure what the JSON brings)."""
    cols = [c for c in df.columns if c not in DROP_COLUMNS]
    if not music:
        cols = [c for c in cols if not c.startswith(MUSIC_PREFIXES)]
    return cols


def prepare_X(df, cols):
    """Build the model inputs in two versions:
      - X:  categorical columns as pandas 'category' (LightGBM handles them and NaN natively)
      - Xs: categorical columns as strings, missing = "NA" (for scikit-learn one-hot encoding)
    Also returns the list of categorical and numerical columns."""
    X = df[cols].copy()
    cats = [c for c in CATEGORICAL if c in cols]
    for c in cats:
        X[c] = X[c].astype("category")

    Xs = X.copy()
    for c in cats:
        Xs[c] = Xs[c].astype(str).replace("nan", "NA")

    nums = [c for c in cols if c not in cats]
    return X, Xs, cats, nums


def align_categories(X_test, X_train):
    """Give the test set exactly the same categories as the training set
    (otherwise LightGBM would map the category codes differently)."""
    X_test = X_test.copy()
    for c in X_train.select_dtypes("category"):
        X_test[c] = pd.Categorical(X_test[c], categories=X_train[c].cat.categories)
    return X_test
