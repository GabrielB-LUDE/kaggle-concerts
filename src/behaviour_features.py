import numpy as np


def add_user_context_features(df):
    """Each user receives 5 offers (one per concert). These features describe
    the user's behaviour across the 5 offers, so each offer can be compared with the others."""
    df = df.copy()

    # Group the five concert opportunities of each user.
    # transform(...) keeps the original number of rows.
    g = df.groupby("user_id")

    # How many of the 5 concerts did the user wishlist?
    df["user_total_wishlists"] = g["wishlisted"].transform("sum")

    # Total page visits over the 5 concerts, and the share going to THIS concert.
    # Replace 0 with NaN to avoid dividing by zero.
    df["user_total_visits"] = g["event_page_visits_7d"].transform("sum")
    df["visits_share_user"] = df["event_page_visits_7d"] / df["user_total_visits"].replace(0, np.nan)

    # How many travel searches towards a concert city did the user make?
    df["user_n_travel_to_venue"] = g["travel_to_venue"].transform("sum")

    # Education as an ordered number (secondary < undergraduate < postgraduate).
    df["education_ord"] = df["education"].map({"secondary": 0, "undergraduate": 1, "postgraduate": 2})

    return df


def add_ranking_features(df):
    """Compare the five concert artists offered to each user,
    using the recency-weighted listening score."""
    df = df.copy()
    g = df.groupby("user_id")["a_weighted_score"]

    # Rank of this artist among the user's 5 concert artists.
    # ascending=False: the favourite artist is rank 1.
    # method="min" gives tied artists the same best rank.
    # Users buy ~73% of the time for their favourite artist vs ~7% for their 5th.
    df["a_rank_in_user"] = g.rank(ascending=False, method="min")

    # The artist's share of the user's total score over the 5 concert artists.
    df["a_score_share_user"] = df["a_weighted_score"] / g.transform("sum").replace(0, np.nan)

    return df
