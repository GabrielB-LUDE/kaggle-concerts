import numpy as np
import pandas as pd

from .recency_features import build_user_recency, build_artist_recency, weighted_artist_score

# The 5 artists who give a concert (one offer per artist for every user).
CONCERT_ARTISTS = ["A01", "A02", "A03", "A04", "A05"]

# Final column order of the user table (kept fixed so that results are reproducible:
# LightGBM samples columns by position, so changing the order changes the model slightly).
USER_COLUMNS = ["u_n_tracks", "u_n_sessions", "u_listen_hours", "u_search_rate", "u_save_rate",
                "u_completion", "u_days_since_last", "u_span_days", "u_n_artists", "u_tracks_7d",
                "u_tracks_30d", "u_tracks_per_session", "u_n_concert_artists"]


def prepare_music_columns(df_music):
    """PREPARE NEW COLUMNS IN THE MUSIC DATAFRAME
    df_music: one row = one track played by a user"""
    df_music = df_music.copy()

    # Proportion of each track listened to.
    # Example: 90 seconds played / 180 seconds = 0.5. clip(0, 1) keeps it between 0 and 1.
    df_music["completion"] = (df_music["played_ms"] / df_music["track_ms"]).clip(0, 1)

    # A track is "completed" if at least 90% was played, "skipped" if less than 30%.
    df_music["completed"] = df_music["completion"] >= 0.9
    df_music["skipped"] = df_music["completion"] < 0.3

    return df_music


def build_user_features(df_music):
    """CREATE USER-LEVEL FEATURES (overall listening behaviour, independent of the concert).
    Returns one row per user, indexed by music_app_user_id.
    df_music must contain 'completion', 'searched' and 'days_ago'."""

    # Group all tracks belonging to the same user.
    g = df_music.groupby("music_app_user_id")

    df_activity = pd.DataFrame({
        "u_n_tracks": g.size(),                               # number of plays
        "u_n_sessions": g["session_id"].nunique(),            # number of sessions
        "u_listen_hours": g["played_ms"].sum() / 3.6e6,       # ms -> hours
        "u_search_rate": g["searched"].mean(),                # share of plays started by a search
        "u_save_rate": g["saved"].mean(),                     # share of plays saved
        "u_completion": g["completion"].mean(),               # average share of a track listened to
        "u_n_artists": g["artist_id"].nunique(),              # number of DIFFERENT artists
    })

    # Recency: days since last play, history length, plays in the last 7 / 30 days.
    df_activity = df_activity.join(build_user_recency(df_music))

    # Average number of tracks per session.
    df_activity["u_tracks_per_session"] = df_activity["u_n_tracks"] / df_activity["u_n_sessions"]

    # How many of the 5 concert artists does the user listen to at all?
    ca = df_music[df_music["artist_id"].isin(CONCERT_ARTISTS)]
    df_activity["u_n_concert_artists"] = ca.groupby("music_app_user_id")["artist_id"].nunique()
    df_activity["u_n_concert_artists"] = df_activity["u_n_concert_artists"].fillna(0)

    return df_activity[USER_COLUMNS]


def build_artist_features(df_music):
    """CREATE USER x CONCERT-ARTIST FEATURES (affinity for each of the 5 concert artists).
    Each row represents a combination of one user and one concert artist."""

    # Keep only the plays of the 5 concert artists.
    ca = df_music[df_music["artist_id"].isin(CONCERT_ARTISTS)]

    # Each group contains all the tracks played by a particular user for a particular artist.
    g = ca.groupby(["music_app_user_id", "artist_id"])

    df_artist = pd.DataFrame({
        "a_plays": g.size(),                                  # number of plays of the artist
        "a_hours": g["played_ms"].sum() / 3.6e6,              # listening time in hours
        "a_search_plays": g["searched"].sum(),                # plays started by a search
        "a_saved": g["saved"].sum(),                          # plays saved to the library
        "a_completion": g["completion"].mean(),               # average completion
        "a_completed_plays": g["completed"].sum(),            # plays listened to >= 90%
        "a_skip_rate": g["skipped"].mean(),                   # share of plays skipped (< 30%)
        "a_distinct_tracks": g["track_id"].nunique(),         # different songs of the artist
        "a_sessions": g["session_id"].nunique(),              # sessions containing the artist
    })

    # Recency: days since last/first play, plays in the last 7/30 days, recent searches.
    df_artist = df_artist.join(build_artist_recency(ca))

    # Rates: what share of the plays of this artist are searched / saved.
    df_artist["a_search_rate"] = df_artist["a_search_plays"] / df_artist["a_plays"]
    df_artist["a_save_rate"] = df_artist["a_saved"] / df_artist["a_plays"]

    # Recency-weighted engagement score (half-life 30 days; search & save weigh more).
    df_artist["a_weighted_score"] = weighted_artist_score(ca)

    # Transform the two indexes into normal columns to merge with the CSV.
    return df_artist.reset_index()


def build_genre_shares(df_music):
    """Share of listening TIME per genre for each user (wide table:
    one row = one user, one column = one genre, each row sums to 1)."""
    ms = df_music.pivot_table(index="music_app_user_id", columns="genre", values="played_ms",
                              aggfunc="sum", fill_value=0)
    return ms.div(ms.sum(axis=1), axis=0)


def add_music_features(df, status, df_activity, df_artist):
    """Add the listening features to a CSV DataFrame (train or test)."""

    # Create a copy to avoid modifying the original CSV.
    df = df.copy()

    # ACCOUNT STATUS: 4 distinct situations.
    #   unlinked = no music account linked to the ticket account
    #   active   = listening history available
    #   empty    = account linked but nothing listened to
    #   missing  = account linked but history unavailable
    # These users buy much more often than active ones, so their blanks must NOT become 0.
    df["app_status"] = df["music_app_user_id"].map(status)
    df.loc[df["music_app_user_id"].isna(), "app_status"] = "unlinked"
    for s in ["unlinked", "active", "empty", "missing"]:
        df[f"app_{s}"] = (df["app_status"] == s).astype(int)

    # Merge the general listening features (match the CSV user ID with df_activity's index).
    # how="left" keeps every original CSV row.
    df = df.merge(df_activity, left_on="music_app_user_id", right_index=True,
                  how="left", validate="many_to_one")

    # Merge the artist features on BOTH the user ID and the concert artist ID:
    # how much does the user listen to the artist of THIS concert?
    df = df.merge(df_artist, on=["music_app_user_id", "artist_id"],
                  how="left", validate="many_to_one")

    # For an ACTIVE account, no plays of the artist really means 0 (not unknown).
    # Rates and recencies stay NaN: they are undefined without any play.
    a_cols = [c for c in df_artist.columns if c.startswith("a_")]
    undefined = ("a_completion", "a_skip_rate", "a_search_rate", "a_save_rate",
                 "a_days_since_last", "a_days_since_first")
    zero_cols = [c for c in a_cols if c not in undefined]
    active = df["app_status"] == "active"
    df.loc[active, zero_cols] = df.loc[active, zero_cols].fillna(0)

    # Share of all the user's plays / listening time that goes to the concert artist.
    df["a_share_tracks"] = df["a_plays"] / df["u_n_tracks"]
    df["a_share_hours"] = df["a_hours"] / df["u_listen_hours"]

    return df


def add_genre_share(df, genre_shares, artist_genres):
    """User x concert genres: how much of the user's listening is in the concert's genres.
      - g_concert_genre_share: sum of the shares of all the artist's genres
      - g_max_genre_share:     share of the user's favourite genre among them
      - g_main_genre_share:    share of the artist's main (first) genre
    NaN for users without a listening history."""
    df = df.copy()

    # One row of genre shares per CSV row (NaN row if the user has no history).
    rows = genre_shares.reindex(df["music_app_user_id"]).to_numpy()
    genre_idx = {g: i for i, g in enumerate(genre_shares.columns)}
    concert_genres = df["artist_id"].map(artist_genres)

    sum_share, max_share, main_share = [], [], []
    for row, genres in zip(rows, concert_genres):
        # No listening history -> the preferences are unknown.
        if np.isnan(row).all():
            sum_share.append(np.nan); max_share.append(np.nan); main_share.append(np.nan)
            continue
        values = [row[genre_idx[g]] for g in genres if g in genre_idx]
        sum_share.append(np.sum(values))
        max_share.append(np.max(values))
        main_share.append(row[genre_idx[genres[0]]] if genres[0] in genre_idx else 0)

    df["g_concert_genre_share"] = sum_share
    df["g_max_genre_share"] = max_share
    df["g_main_genre_share"] = main_share
    return df
