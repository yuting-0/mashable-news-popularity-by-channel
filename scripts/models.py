import sys
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.model_selection import train_test_split


# ---- save everything that prints to output.txt (and still show it on screen)
class Tee:
    def __init__(self, *files):
        self.files = files
    def write(self, s):
        for f in self.files:
            f.write(s)
    def flush(self):
        for f in self.files:
            f.flush()

out = open("output.txt", "w", encoding="utf-8")
sys.stdout = Tee(sys.__stdout__, out)

CSV = "OnlineNewsPopularity.csv"


# ================================================================ 1. CLEAN
df = pd.read_csv(CSV)
df.columns = df.columns.str.strip()
df = df[df["n_unique_tokens"] <= 1].copy()          # drop the 1 impossible row

channels = {
    "Business": "data_channel_is_bus",
    "Entertainment": "data_channel_is_entertainment",
    "Lifestyle": "data_channel_is_lifestyle",
    "Social Media": "data_channel_is_socmed",
    "Tech": "data_channel_is_tech",
    "World": "data_channel_is_world",
}
df["channel"] = None
for name, col in channels.items():
    df.loc[df[col] == 1, "channel"] = name
df = df[df["channel"].notna()].copy()                # keep articles with a channel
print("Articles with a channel:", len(df))            # expect 33509


# ============================================== 2. NEW VARIABLES / RENAME
dates = df["url"].str.extract(r"/(\d{4})/(\d{2})/(\d{2})/").astype(int)
df["year"], df["month"] = dates[0], dates[1]
df["y"] = np.log(df["shares"] + 1)                   # outcome: ln(shares + 1)
df["weekend"] = df["is_weekend"]
df["imgs"] = df["num_imgs"]
df["videos"] = df["num_videos"]
df["subj"] = df["global_subjectivity"]
df["tsubj"] = df["title_subjectivity"]
df["ln_words"] = np.log(df["n_tokens_content"] + 1)
df["title_len"] = df["n_tokens_title"]
df["links"] = df["num_hrefs"]
df["days_online"] = df["timedelta"] / 100

KEY = "weekend + imgs + videos + subj + tsubj"
CTRL = "ln_words + title_len + links"
TIME = "C(year) + C(month) + days_online"


# ======================================== 3. MODELS 1 AND 2 (TABLE 4)
print("\n===== TABLE 4: Models 1 and 2 =====")
m1 = smf.ols(f"y ~ {KEY} + {CTRL}", df).fit(cov_type="HC3")
m2 = smf.ols(f"y ~ {KEY} + {CTRL} + C(channel, Treatment('World'))", df).fit(cov_type="HC3")
print("\nModel 1 (no channel terms)\n", m1.summary().tables[1], "\nR2 =", round(m1.rsquared, 3))
print("\nModel 2 (channel intercepts)\n", m2.summary().tables[1], "\nR2 =", round(m2.rsquared, 3))


# ============ 4. MODEL 3: SEPARATE REGRESSION WITHIN EACH CHANNEL (TABLE 5)
print("\n===== TABLE 5: Model 3, separate regression within each channel =====")
chan_models = {}
for ch, sub in df.groupby("channel"):
    m = smf.ols(f"y ~ {KEY} + {CTRL}", sub).fit(cov_type="HC3")
    chan_models[ch] = m
    res = pd.DataFrame({"coef": m.params, "se": m.bse, "p": m.pvalues})
    print(f"\n--- {ch} (n={len(sub)}, R2={m.rsquared:.3f}) ---")
    print(res.loc[["weekend", "imgs", "videos", "subj", "tsubj"]].round(3))


# ============================ 5. FORMATTED TABLES 4 AND 5 (paste into Word)
def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""

def cell(m, var):
    return f"{m.params[var]:.3f}{stars(m.pvalues[var])} ({m.bse[var]:.3f})"

ALL_LABELS = {"weekend": "Weekend", "imgs": "Images", "videos": "Videos",
              "subj": "Global subjectivity", "tsubj": "Title subjectivity",
              "ln_words": "ln(Words)", "title_len": "Title length", "links": "Links"}
KEY_LABELS = {k: ALL_LABELS[k] for k in ["weekend", "imgs", "videos", "subj", "tsubj"]}
order = ["Business", "Entertainment", "Lifestyle", "Social Media", "Tech", "World"]

t4 = pd.DataFrame({"Variable": list(ALL_LABELS.values()),
                   "Model 1: no channel terms": [cell(m1, v) for v in ALL_LABELS],
                   "Model 2: channel intercepts": [cell(m2, v) for v in ALL_LABELS]})
t4.loc[len(t4)] = ["R²", f"{m1.rsquared:.3f}", f"{m2.rsquared:.3f}"]

t5 = pd.DataFrame({"Variable": list(KEY_LABELS.values())})
for ch in order:
    t5[ch] = [cell(chan_models[ch], v) for v in KEY_LABELS]
t5.loc[len(t5)] = ["N"] + [f"{int(chan_models[ch].nobs):,}" for ch in order]
t5.loc[len(t5)] = ["R²"] + [f"{chan_models[ch].rsquared:.3f}" for ch in order]

print("\n===== TABLE 4 (formatted) =====")
print(t4.to_string(index=False))
print("\n===== TABLE 5 (formatted) =====")
print(t5.to_string(index=False))
t4.to_csv("table4.csv", index=False, encoding="utf-8-sig")
t5.to_csv("table5.csv", index=False, encoding="utf-8-sig")


# ---- coefficient plot with 95% confidence intervals
import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
for ax, var in zip(axes, ["weekend", "imgs", "subj"]):
    coefs = [chan_models[ch].params[var] for ch in order]
    ci = [chan_models[ch].conf_int().loc[var] for ch in order]
    err = [[c - lo for c, (lo, hi) in zip(coefs, ci)],
           [hi - c for c, (lo, hi) in zip(coefs, ci)]]
    ax.errorbar(coefs, range(len(order)), xerr=err, fmt="o", capsize=3)
    ax.axvline(0, color="gray", linestyle=":")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order)
    ax.set_title(ALL_LABELS[var])
plt.tight_layout()
plt.savefig("coef_by_channel.png", dpi=150)
plt.show()


# ====================== 6. OPTIONAL: ROBUSTNESS CHECK (time controls, outliers)
print("\n===== TABLE 7 (optional): Robustness checks =====")
lo, hi = df["shares"].quantile([0.01, 0.99])
trim = df[(df["shares"] >= lo) & (df["shares"] <= hi)].copy()
trim["imgs"] = trim["imgs"].clip(upper=df["imgs"].quantile(0.99))
trim["videos"] = trim["videos"].clip(upper=df["videos"].quantile(0.99))
for label, data in [("+ time controls", df), ("outliers trimmed (+ time)", trim)]:
    print(f"\nRobustness: {label}")
    for ch, sub in data.groupby("channel"):
        m = smf.ols(f"y ~ {KEY} + {CTRL} + {TIME}", sub).fit(cov_type="HC3")
        print(f"{ch:14s}", m.params[["weekend", "imgs", "subj"]].round(3).to_dict())


# ========================= 7. OPTIONAL: TRAIN / TEST SPLIT (TABLE 6)
print("\n===== TABLE 6 (optional): Test-set fit =====")
train, test = train_test_split(df, test_size=0.2, random_state=42, stratify=df["channel"])
print("train/test sizes:", len(train), len(test))      # 26807 6702
base_rmse = np.sqrt(np.mean((test["y"] - train["y"].mean()) ** 2))

def score(pred):
    mse = np.mean((test["y"] - pred) ** 2)
    return 1 - mse / base_rmse**2, np.sqrt(mse)

specs = {
    "OLS, no channel terms": f"y ~ {KEY} + {CTRL} + {TIME}",
    "OLS, channel intercepts": f"y ~ {KEY} + {CTRL} + {TIME} + C(channel)",
    "OLS, channel intercepts + slopes": f"y ~ C(channel) * ({KEY}) + {CTRL} + {TIME}",
}
print(f"{'Mean only (benchmark)':34s} R2=  0.0%  RMSE={base_rmse:.3f}")
for label, f in specs.items():
    fit = smf.ols(f, train).fit()
    r2, rmse = score(fit.predict(test))
    print(f"{label:34s} R2={r2*100:5.1f}%  RMSE={rmse:.3f}")


# ---- joint test: do the slopes differ across channels?
restricted = smf.ols(f"y ~ {KEY} + {CTRL} + {TIME} + C(channel)", df).fit()
full = smf.ols(f"y ~ C(channel) * ({KEY}) + {CTRL} + {TIME}", df).fit()
print("F-test for channel interactions:", full.compare_f_test(restricted))


# ---- finish: restore normal printing and close the file
sys.stdout = sys.__stdout__
out.close()
