import pandas as pd

from .data_loading import json_to_dataframe, get_account_status, get_artist_genres
from .music_features import (prepare_music_columns, build_user_features, build_artist_features,
                             build_genre_shares, add_music_features, add_genre_share)
from .recency_features import add_days_ago
from .csv_features import add_csv_features
from .behaviour_features import add_user_context_features, add_ranking_features
from .preprocessing import align_categories


def build_music_tables(data):
    """Everything computed ONCE from the JSON (shared by train and test)."""
    # One row = one track played, with completion and recency columns.
    df_music = prepare_music_columns(json_to_dataframe(data))
    df_music = add_days_ago(df_music, data["history_ends_before"])

    return {
        "df_music": df_music,
        "status": get_account_status(data),
        "artist_genres": get_artist_genres(data),
        "df_activity": build_user_features(df_music),     # one row per user
        "df_artist": build_artist_features(df_music),     # one row per user x concert artist
        "genre_shares": build_genre_shares(df_music),     # one row per user, one column per genre
    }


def transform(df, tables):
    """Apply every feature engineering step to ONE CSV (train or test),
    in the same order as the notebook."""
    df = add_csv_features(df)
    df = add_user_context_features(df)
    df = add_music_features(df, tables["status"], tables["df_activity"], tables["df_artist"])
    df = add_ranking_features(df)
    df = add_genre_share(df, tables["genre_shares"], tables["artist_genres"])
    return df


def build_features(train, test, data):
    """Run the whole feature engineering. Returns train_fe and test_fe."""
    tables = build_music_tables(data)
    train_fe, test_fe = transform(train, tables), transform(test, tables)

    # Verify that merging did not create additional rows.
    assert len(train_fe) == len(train)
    assert len(test_fe) == len(test)
    return train_fe, test_fe


def make_submission(model, X_train, test_fe, cols, threshold, sample_path, out_path):
    """Predict the test set with the final model and write the Kaggle submission.
    A row is predicted as a purchase (1) when its probability >= threshold."""
    from .preprocessing import prepare_X

    X_test, _, _, _ = prepare_X(test_fe, cols)
    X_test = align_categories(X_test, X_train)        # same categories as in train
    p_test = model.predict_proba(X_test)[:, 1]

    sub = pd.DataFrame({"row_id": test_fe["row_id"], "buy": (p_test >= threshold).astype(int)})
    sample = pd.read_csv(sample_path)
    assert len(sub) == len(sample) and set(sub["row_id"]) == set(sample["row_id"])
    sub = sample[["row_id"]].merge(sub, on="row_id")  # same row order as the sample file
    sub.to_csv(out_path, index=False)
    return sub
