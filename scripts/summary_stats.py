# Download OnlineNewsPopularity.csv from the UCI Machine Learning Repository
# and place it in the project root. Run from the project root:
# python scripts/summary_stats.py

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

pd.set_option("display.max_columns", None)

# ---- Load and clean ----
df = pd.read_csv("OnlineNewsPopularity.csv")
df.columns = df.columns.str.strip()        # column names have leading spaces

print("Articles before cleaning:", len(df))
df = df[df["n_unique_tokens"] <= 1]        # remove impossible values (a rate can't exceed 1)
print("Articles after cleaning:", len(df))

df["ln_shares"] = np.log1p(df["shares"])   # ln(shares + 1)


# One channel column from the six dummy columns
ch_cols = [c for c in df.columns if c.startswith("data_channel_is_")]
df["channel"] = df[ch_cols].idxmax(axis=1).str.replace("data_channel_is_", "")
df.loc[df[ch_cols].sum(axis=1) == 0, "channel"] = "none"

# ---- Numbers for the Background ----
print("\nMedian shares:", df["shares"].median())
print("Mean shares:", round(df["shares"].mean()))
print("Max shares:", df["shares"].max())


# ---- Summary statistics ----
print("\nShares overall:")
print(df["shares"].describe())

print("\nShares by channel:")
print(df.groupby("channel")["shares"].agg(["count", "mean", "median", "std"]))

print("\nMedian shares, weekday (0) vs weekend (1), by channel:")
print(df.groupby(["channel", "is_weekend"])["shares"].median().unstack())

print("\nAverages by channel:")
print(df.groupby("channel")[["num_imgs", "num_videos", "n_tokens_content",
                             "global_subjectivity", "title_subjectivity"]].mean().round(2))

by_channel = df[df["channel"] != "none"].groupby("channel")["shares"].agg(["count", "mean", "median", "std"]).round(0)
by_channel.to_csv("shares_by_channel.csv")

avgs = df[df["channel"] != "none"].groupby("channel")[["num_imgs", "num_videos", "n_tokens_content",
                                                      "global_subjectivity", "title_subjectivity"]].mean().round(2)
avgs.to_csv("channel_averages.csv")

# ---- Charts ----
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].hist(df["shares"], bins=50)
ax[0].set_title("Shares (raw)")
ax[1].hist(df["ln_shares"], bins=50)
ax[1].set_title("ln(shares + 1)")
plt.tight_layout()
plt.savefig("shares_histograms.png", dpi=150)
plt.show()

weekend = df[df["channel"] != "none"].groupby(["channel", "is_weekend"])["shares"].median().unstack()
weekend.index = weekend.index.map({"bus": "Business", "entertainment": "Entertainment",
                                   "lifestyle": "Lifestyle", "socmed": "Social Media",
                                   "tech": "Tech", "world": "World"})
weekend.columns = ["Weekday", "Weekend"]
weekend.plot(kind="bar", figsize=(9, 4))
plt.title("Median shares: weekday vs weekend")
plt.xlabel("")
plt.ylabel("Median shares")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("weekend_by_channel.png", dpi=150)
plt.show()

print("Share of weekend articles:", df["is_weekend"].mean())
