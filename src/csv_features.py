import numpy as np
import pandas as pd


def haversine(lat1, lon1, lat2, lon2):
    """Geographical distance (in km) between two points
    using their latitude and longitude."""

    # Convert geographical coordinates into radians.
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])

    # Apply the Haversine mathematical formula.
    a = (np.sin((lat2 - lat1) / 2)**2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2)**2)

    # 6371 is the approximate radius of Earth in km.
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def add_csv_features(df):
    """Add price, geographical, timing, travel, engagement and stated-genre
    features built only from the CSV columns."""

    # Protect the original DataFrame.
    df = df.copy()

    # Convert the dates from text to datetime (the raw columns are kept unchanged).
    concert_at = pd.to_datetime(df["concert_at"], utc=True)
    prediction_at = pd.to_datetime(df["prediction_at"], utc=True)

    # ----------------------------------------
    # 1. PRICE FEATURES
    # ----------------------------------------

    # Actual ticket cost, including discount and booking fee.
    df["total_cost"] = df["ticket_price"] * (1 - df["discount_pct"] / 100) + df["booking_fee"]

    # Cost compared with what the user usually spends (NaN for first-time buyers).
    df["cost_vs_typical"] = df["total_cost"] / df["typical_ticket_spend"]

    # Is this concert cheap or expensive compared with the other offers of the same concert?
    # pct=True gives a percentile between 0 and 1.
    df["cost_rank_in_concert"] = df.groupby("concert_id")["ticket_price"].rank(pct=True)

    # Is the ticket discounted? 1 = discount, 0 = no discount.
    df["is_discounted"] = (df["discount_pct"] > 0).astype(int)

    # ----------------------------------------
    # 2. GEOGRAPHICAL FEATURES
    # ----------------------------------------

    # Distance between the user's home and the concert venue.
    df["distance_km"] = haversine(df["home_lat"], df["home_lon"], df["venue_lat"], df["venue_lon"])

    # Does the user live in the same city as the concert?
    df["same_city"] = (df["home_city"] == df["venue_city"]).astype(int)

    # ----------------------------------------
    # 3. TIMING FEATURES
    # ----------------------------------------

    # Number of days between the prediction date and the concert.
    df["days_to_concert"] = (concert_at - prediction_at).dt.total_seconds() / 86400

    # Compare with the user's booking habits: > 0 means earlier than usual.
    df["lead_gap"] = df["days_to_concert"] - df["usual_booking_lead_days"]

    # ----------------------------------------
    # 4. TRAVEL SEARCH (only meaningful if it targets the venue city)
    # ----------------------------------------

    # Did the user search for any travel at all?
    df["has_travel_search"] = df["travel_search_city"].notna().astype(int)

    # Did the user search for travel to the concert city?
    df["travel_to_venue"] = (df["travel_search_city"] == df["venue_city"]).astype(int)

    # Days between the searched arrival date and the concert (only for the venue city).
    arrival = pd.to_datetime(df["travel_search_arrival"], utc=True)
    df["travel_arrival_gap_days"] = np.where(df["travel_to_venue"] == 1,
                                             (concert_at - arrival).dt.total_seconds() / 86400, np.nan)

    # Strongest signal: right city AND arrival within 3 days of the concert.
    df["travel_match_date"] = ((df["travel_to_venue"] == 1)
                               & (df["travel_arrival_gap_days"].abs() <= 3)).astype(int)

    # ----------------------------------------
    # 5. ENGAGEMENT AND STATED GENRE
    # ----------------------------------------

    # Missing page-visit information (1 = missing, 0 = available).
    df["visits_missing"] = df["event_page_visits_7d"].isna().astype(int)

    # Stated favourite genre: missing? part of the concert genres? the concert's main genre?
    df["fav_genre_missing"] = df["stated_favourite_genre"].isna().astype(int)
    df["fav_genre_in_concert"] = [int(isinstance(f, str) and f in g.split("|"))
                                  for f, g in zip(df["stated_favourite_genre"], df["genres"])]
    df["fav_genre_is_main"] = [int(isinstance(f, str) and f == g.split("|")[0])
                               for f, g in zip(df["stated_favourite_genre"], df["genres"])]

    # Number of genres of the concert ("pop|alternative" -> 2).
    df["n_concert_genres"] = df["genres"].str.count(r"\|") + 1

    return df
