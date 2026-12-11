import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE = "#3b6ea5"


def missing_table(df):
    """Share of missing values for every column that has at least one (a blank is not a zero!)."""
    na = df.isna().mean()
    return na[na > 0].sort_values(ascending=False).to_frame("missing_share")


def plot_purchases_per_user(train):
    """Left: how many of the 5 concerts each user bought.
    Right: correlation of purchases between concerts (do fans of one buy the other?)."""
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))

    train.groupby("user_id")["buy"].sum().value_counts().sort_index().plot.bar(ax=ax[0], color=BLUE)
    ax[0].set(title="Concerts bought per user", xlabel="Number of concerts", ylabel="Users")

    # One row per user, one column per concert, 1 = bought.
    corr = train.pivot_table(index="user_id", columns="concert_id", values="buy").corr()
    im = ax[1].imshow(corr, cmap="RdBu_r", vmin=-.3, vmax=.3)
    ax[1].set_xticks(range(5), corr.columns); ax[1].set_yticks(range(5), corr.index)
    for i in range(5):
        for j in range(5):
            ax[1].text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
    ax[1].set_title("Purchase correlation between concerts")
    plt.colorbar(im, ax=ax[1])
    plt.tight_layout()
    plt.show()


def plot_listening_overview(df_music):
    """Distribution of plays per account, of play recency and of track completion."""
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    df_music.groupby("music_app_user_id").size().clip(upper=1000).hist(bins=50, ax=ax[0], color=BLUE)
    ax[0].set_title("Track events per account")
    df_music["days_ago"].hist(bins=60, ax=ax[1], color=BLUE)
    ax[1].set_title("Play recency (days before Oct 1)")
    df_music["completion"].hist(bins=50, ax=ax[2], color=BLUE)
    ax[2].set_title("Completion rate (played/track)")
    plt.tight_layout()
    plt.show()


def bar_purchase_rate(ax, df, col, title):
    """Purchase rate for each value of a column (NaN shown as 'NA').
    The dashed line is the overall purchase rate; n = number of rows."""
    m = df.groupby(col, dropna=False, observed=False)["buy"].agg(["mean", "size"])
    labels = ["NA" if (isinstance(i, float) and np.isnan(i)) else str(i) for i in m.index]
    ax.bar(labels, m["mean"], color=BLUE)
    ax.axhline(df["buy"].mean(), ls="--", c="gray")
    ax.set_title(title); ax.set_ylabel("Purchase rate")
    for i, (v, n) in enumerate(zip(m["mean"], m["size"])):
        ax.text(i, v + .01, f"n={n}", ha="center", fontsize=7)


def plot_purchase_rate_grid(train_fe):
    """3 x 3 grid: purchase rate according to the most informative features."""
    df = train_fe.copy()

    # Bucket the share of the user's plays that go to the concert artist.
    df["_share"] = pd.cut(df["a_share_tracks"], [-1e-9, 0, .02, .05, .1, .2, 1],
                          labels=["0", "≤2%", "2-5%", "5-10%", "10-20%", ">20%"])
    # Type of travel search: city + date match / right city only / other city / none.
    df["_travel"] = np.select([df["travel_match_date"] == 1, df["travel_to_venue"] == 1,
                               df["has_travel_search"] == 1],
                              ["city+date", "city only", "other city"], "none")

    panels = [("concert_id", "Concert"),
              ("a_rank_in_user", "Artist's rank for the user (1 = favourite)"),
              ("app_status", "Music account status"),
              ("_share", "Share of plays for the artist"),
              ("event_page_visits_7d", "Event page visits (7d)"),
              ("_travel", "Travel search"),
              ("spending_capacity_band", "Spending capacity band"),
              ("wishlisted", "Wishlisted"),
              ("fav_genre_in_concert", "Stated genre ∈ concert genres")]

    fig, axs = plt.subplots(3, 3, figsize=(15, 12))
    for ax, (col, title) in zip(axs.flat, panels):
        bar_purchase_rate(ax, df, col, title)
    plt.tight_layout()
    plt.show()
