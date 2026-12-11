import numpy as np
import pandas as pd


def add_days_ago(df_music, history_end):
    """Calculate how many days before the end of the history each track was played.
    history_end: reference date = end of the listening history (1 October 2026)."""
    df_music = df_music.copy()

    # Convert the listening date into datetime format.
    df_music["played_at"] = pd.to_datetime(df_music["played_at"], utc=True)

    # Difference in seconds converted into (decimal) days.
    snapshot = pd.Timestamp(history_end)
    df_music["days_ago"] = (snapshot - df_music["played_at"]).dt.total_seconds() / 86400

    return df_music


def build_user_recency(df_music):
    """Recency features per user (df_music must contain 'days_ago').
    One row = one user."""
    g = df_music.groupby("music_app_user_id")
    df_recency = pd.DataFrame({
        # Days since the user's last play: min() retrieves the most recent event.
        "u_days_since_last": g["days_ago"].min(),
        # Length of the listening history (oldest play - most recent play).
        "u_span_days": g["days_ago"].max() - g["days_ago"].min(),
        # Number of plays during the last 7 and 30 days.
        "u_tracks_7d": df_music[df_music["days_ago"] <= 7].groupby("music_app_user_id").size(),
        "u_tracks_30d": df_music[df_music["days_ago"] <= 30].groupby("music_app_user_id").size(),
    })

    # NaN in the counts means the user had no plays in that period -> 0.
    df_recency[["u_tracks_7d", "u_tracks_30d"]] = df_recency[["u_tracks_7d", "u_tracks_30d"]].fillna(0)
    return df_recency


def build_artist_recency(ca):
    """Recency features per user x concert artist.
    ca: listening events restricted to the 5 concert artists."""
    keys = ["music_app_user_id", "artist_id"]
    g = ca.groupby(keys)
    recent_30d = ca[ca["days_ago"] <= 30]

    df_artist_recency = pd.DataFrame({
        # Days since the user last / first listened to this artist.
        "a_days_since_last": g["days_ago"].min(),
        "a_days_since_first": g["days_ago"].max(),
        # Number of plays of this artist in the last 7 and 30 days.
        "a_plays_7d": ca[ca["days_ago"] <= 7].groupby(keys).size(),
        "a_plays_30d": recent_30d.groupby(keys).size(),
        # Plays started by a search in the last 30 days: the user actively
        # looked for the artist shortly before the prediction date.
        "a_search_plays_30d": recent_30d[recent_30d["searched"]].groupby(keys).size(),
    })

    # Replace missing recent play counts with zero.
    count_cols = ["a_plays_7d", "a_plays_30d", "a_search_plays_30d"]
    df_artist_recency[count_cols] = df_artist_recency[count_cols].fillna(0)
    return df_artist_recency


def weighted_artist_score(ca, half_life=30):
    """Recency-weighted engagement of each user with each concert artist.

    Every play counts for:
        exp(-days_ago / half_life)        -> recent plays weigh more (~30-day decay)
      x (1 + searched + 2 * saved)        -> a search counts double, a save triple
      x completion                        -> a skipped track barely counts
    The score is the sum over all plays of this artist by this user."""
    w = (np.exp(-ca["days_ago"] / half_life)
         * (1 + ca["searched"] + 2 * ca["saved"])
         * ca["completion"])
    return w.groupby([ca["music_app_user_id"], ca["artist_id"]]).sum()
