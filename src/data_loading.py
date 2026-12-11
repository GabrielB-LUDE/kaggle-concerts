import json
import os

import pandas as pd


def load_data(data_dir="."):
    """Read the training CSV, the testing CSV and the music app JSON.

    data_dir: folder that contains train.csv, test.csv and music_app.json.
    Returns (train DataFrame, test DataFrame, raw JSON dictionary)."""
    train = pd.read_csv(os.path.join(data_dir, "train.csv"))
    test = pd.read_csv(os.path.join(data_dir, "test.csv"))

    with open(os.path.join(data_dir, "music_app.json"), "r") as f:
        data = json.load(f)

    return train, test, data


def json_to_dataframe(data):
    """Flatten the nested JSON (accounts -> sessions -> tracks) into a table.
    One row = one track played by a user.

    Two columns are already converted to booleans here:
      - searched: True if the user started the track through a search
                  (a strong sign of active interest, unlike autoplay)
      - saved:    True if the track was saved to the user's library."""
    rows = []
    for account in data["accounts"]:
        user = account["music_app_user_id"]
        for session in account["sessions"]:
            for track in session["tracks"]:
                rows.append((user, session["session_id"], track["played_at"], track["artist_id"],
                             track["genre"], track["track_id"], track["played_ms"], track["track_ms"],
                             track["source"] == "search", bool(track["saved"])))

    return pd.DataFrame(rows, columns=["music_app_user_id", "session_id", "played_at", "artist_id",
                                       "genre", "track_id", "played_ms", "track_ms", "searched", "saved"])


def get_account_status(data):
    """Return a dictionary {music_app_user_id: activity_status}.
    The status is "active" (has a listening history), "empty" (account exists
    but nothing was played) or "missing" (history not available)."""
    status = {}

    # Go through each account in the JSON data
    for account in data["accounts"]:
        # Add the user ID as the key and the activity status as the value
        status[account["music_app_user_id"]] = account["activity_status"]

    return status


def get_artist_genres(data):
    """Return a dictionary {artist_id: list of genres}.
    The first genre of the list is the artist's main genre."""
    artist_genres = {}

    # Go through every artist in the JSON catalog.
    for artist in data["catalog"]["artists"]:
        # Store the artist ID as the key and the list of genres as the value.
        artist_genres[artist["artist_id"]] = artist["genres"]

    return artist_genres


def find_file(name, folders=(".", "..", "data")):
    """Return the first existing path of a file among several folders
    (useful for sample_submission.csv, which may live one level up)."""
    for folder in folders:
        path = os.path.join(folder, name)
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"{name} not found in {folders}")
