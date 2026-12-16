"""Tool wear in milling: DOE analysis, sensor-based surrogate model and Bayesian optimisation.

Data: NASA Ames milling data set (Agogino & Goebel, NASA PCoE; doi:10.57702/gyktdj4m).
16 experiments ("cases") on a Matsuura MC-510V machining centre, 70 mm face mill with 6 KC710 inserts,
cutting speed 200 m/min. Factors: depth of cut (0.75 / 1.5 mm), feed (0.25 / 0.5 mm/rev), material
(1 = cast iron, 2 = stainless steel J45). That is a 2^3 full factorial, each cell run twice.
Each run logs flank wear VB (mm, measured with a microscope) and six signals sampled at 250 Hz:
spindle motor current AC/DC, table and spindle vibration, table and spindle acoustic emission.
Case 6 has a single run and is dropped.

Steps
1. Tool life per case = cutting time until VB reaches 0.3 mm (the usual flank-wear limit, ISO 8688-1),
   linearly interpolated between measurements.
2. DOE: fit log(tool life) ~ main effects + two-way interactions (coded -1/+1), ANOVA and effect sizes.
3. Surrogate: predict VB of each run from (a) cutting settings + time only and (b) settings + time +
   signal features. Grouped 5-fold CV by case, so the model is always tested on an unseen experiment.
4. Process choice: a Gaussian-process model of log(tool life) over feed and depth of cut (per material),
   used to (a) estimate metal removed per tool edge across the whole window and (b) suggest the next
   experiment with expected improvement (Bayesian optimisation).

Run: python analysis.py   (downloads data/nasa_milling.parquet on first run)
"""
from pathlib import Path
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm
from scipy.stats import norm
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
VB_LIMIT = 0.3          # mm
SPEED = 200             # m/min, fixed in the data set
CUTTER_D = 70           # mm; width of cut taken as the cutter diameter (face milling, full engagement)
INSERTS = 6
SIGNALS = ["smcAC", "smcDC", "vib_table", "vib_spindle", "AE_table", "AE_spindle"]
MAT = {1: "cast iron", 2: "steel"}

DATA = ROOT / "data/nasa_milling.parquet"
if not DATA.exists():   # ~14 MB copy of the NASA files, hosted on Hugging Face
    import urllib.request
    DATA.parent.mkdir(exist_ok=True)
    urllib.request.urlretrieve(
        "https://huggingface.co/datasets/jonasmaltebecker/nasa_milling/resolve/main/data.parquet", DATA)
d = pd.read_parquet(DATA)
d = d[d["case"] != 6].reset_index(drop=True)

# ---------------- 1. tool life per case ----------------
def life_to_limit(g):
    g = g.dropna(subset=["VB"]).sort_values("time")
    t, vb = g["time"].to_numpy(float), g["VB"].to_numpy(float)
    above = np.nonzero(vb >= VB_LIMIT)[0]
    if len(above) == 0:
        return np.nan
    i = above[0]
    if i == 0:
        return t[0]
    return t[i - 1] + (VB_LIMIT - vb[i - 1]) * (t[i] - t[i - 1]) / (vb[i] - vb[i - 1])

cases = (d.groupby("case")
         .agg(DOC=("DOC", "first"), feed=("feed", "first"), material=("material", "first"), runs=("run", "size"))
         .reset_index())
cases["tool_life_min"] = [life_to_limit(d[d["case"] == c]) for c in cases["case"]]
# metal removed before the limit (cm^3): MRR = feed/rev * rev/min * DOC * width
rpm = SPEED * 1000 / (np.pi * CUTTER_D)
cases["MRR_cm3_min"] = cases["feed"] * rpm * cases["DOC"] * CUTTER_D / 1000
cases["metal_removed_cm3"] = cases["MRR_cm3_min"] * cases["tool_life_min"]
cases.round(3).to_csv(OUT / "tool_life_by_case.csv", index=False)

# ---------------- 2. DOE ----------------
doe = cases.copy()
doe["A_doc"] = np.where(doe["DOC"] > 1, 1, -1)
doe["B_feed"] = np.where(doe["feed"] > 0.3, 1, -1)
doe["C_steel"] = np.where(doe["material"] == 2, 1, -1)
doe["log_life"] = np.log(doe["tool_life_min"])
fit = smf.ols("log_life ~ (A_doc + B_feed + C_steel)**2", data=doe).fit()
anova = anova_lm(fit, typ=2)
anova.round(4).to_csv(OUT / "doe_anova.csv")
effects = (2 * fit.params.drop("Intercept"))           # effect = change from low to high level, in log units
eff = pd.DataFrame({"effect_log": effects, "p_value": fit.pvalues.drop("Intercept")})
eff["life_multiplier_low_to_high"] = np.exp(eff["effect_log"])
eff = eff.reindex(eff["effect_log"].abs().sort_values(ascending=False).index)
eff.round(4).to_csv(OUT / "doe_effects.csv")

fig, ax = plt.subplots(figsize=(6, 3.4))
labels = {"A_doc": "Depth of cut", "B_feed": "Feed", "C_steel": "Material (steel vs cast iron)",
          "A_doc:B_feed": "Depth × feed", "A_doc:C_steel": "Depth × material", "B_feed:C_steel": "Feed × material"}
ax.barh([labels[i] for i in eff.index][::-1], eff["effect_log"][::-1],
        color=["#c0392b" if p < 0.05 else "#9aa7b4" for p in eff["p_value"][::-1]])
ax.axvline(0, color="k", lw=0.8)
ax.set_xlabel("Effect on log(tool life), low → high level  (red = p < 0.05)")
ax.set_title("2³ factorial: what shortens tool life")
fig.tight_layout(); fig.savefig(OUT / "doe_effects.png", dpi=150); plt.close(fig)

# ---------------- 3. surrogate model for VB ----------------
def sig_feats(row):
    f = {}
    for s in SIGNALS:
        x = np.asarray(row[s], float)
        x = x[1000:8000]                                # drop entry/exit of the cut
        f[f"{s}_rms"] = np.sqrt(np.mean(x ** 2))
        f[f"{s}_std"] = x.std()
        f[f"{s}_p2p"] = np.percentile(x, 99) - np.percentile(x, 1)
    return pd.Series(f)

runs = d.dropna(subset=["VB"]).reset_index(drop=True)
F = runs.apply(sig_feats, axis=1)
base_cols = ["DOC", "feed", "material", "time"]
# Raw signal levels depend mostly on the cutting settings. What tracks wear is how much a signal has
# changed since the tool was new, so each feature is also expressed relative to the first run of that
# case (a baseline you can record on the shop floor when a fresh insert goes in).
first = d.sort_values("time").groupby("case").head(1).set_index("case")
F0 = first.apply(sig_feats, axis=1)
Fd = (F.values / F0.loc[runs["case"]].values) - 1
Fd = pd.DataFrame(Fd, columns=[f"{c}_chg" for c in F.columns])
Xb = runs[base_cols]
Xs = pd.concat([runs[base_cols], F], axis=1)
Xd = pd.concat([runs[base_cols], Fd], axis=1)
yv = runs["VB"]
groups = runs["case"]
cv = GroupKFold(n_splits=5)

surrogates = {
    "Settings + time, ridge": (make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13))), Xb),
    "Settings + time, boosted trees": (GradientBoostingRegressor(n_estimators=300, max_depth=2, learning_rate=0.05,
                                                                 subsample=0.8, random_state=0), Xb),
    "Settings + time + sensor features, boosted trees": (GradientBoostingRegressor(
        n_estimators=300, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=0), Xs),
    "Settings + time + sensor change vs new tool, boosted trees": (GradientBoostingRegressor(
        n_estimators=300, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=0), Xd),
}
sur_rows, preds = [], {}
for name, (m, X) in surrogates.items():
    p = cross_val_predict(m, X, yv, groups=groups, cv=cv)
    preds[name] = p
    sur_rows.append({"model": name, "MAE_mm": mean_absolute_error(yv, p), "R2": r2_score(yv, p)})
sur = pd.DataFrame(sur_rows)
sur.round(4).to_csv(OUT / "surrogate_cv.csv", index=False)

best_sur = sur.sort_values("MAE_mm").iloc[0]["model"]
fig, ax = plt.subplots(figsize=(4.6, 4.2))
ax.scatter(yv, preds[best_sur], s=14, c=runs["material"].map({1: "#1a56b0", 2: "#c0392b"}), alpha=0.75)
lim = [0, max(yv.max(), preds[best_sur].max()) * 1.05]
ax.plot(lim, lim, "k--", lw=0.8); ax.axhline(VB_LIMIT, color="gray", ls=":", lw=0.8)
ax.set(xlim=lim, ylim=lim, xlabel="Measured VB (mm)", ylabel="Predicted VB (mm)",
       title="Unseen-experiment CV\n(blue = cast iron, red = steel)")
fig.tight_layout(); fig.savefig(OUT / "surrogate_pred_vs_actual.png", dpi=150); plt.close(fig)

# feature importance of the sensor model (fit on all data, for reading only)
bm, bX = surrogates[best_sur]
gb = bm.fit(bX, yv)
imp_attr = getattr(gb, "feature_importances_", None)
if imp_attr is None:
    imp_attr = np.abs(gb[-1].coef_)
fi = pd.Series(imp_attr, index=bX.columns).sort_values(ascending=False).head(10)
fi.round(4).to_csv(OUT / "surrogate_top_features.csv", header=["importance"])

# ---------------- 4. GP surrogate + Bayesian optimisation ----------------
grid_doc = np.linspace(0.75, 1.5, 31)
grid_feed = np.linspace(0.25, 0.5, 26)
G = np.array([(a, b) for a in grid_doc for b in grid_feed])
bo_rows = []
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, mat in zip(axes, [1, 2]):
    c = cases[cases["material"] == mat]
    Xm = np.column_stack([(c["DOC"] - 0.75) / 0.75, (c["feed"] - 0.25) / 0.25])   # scale to [0, 1]
    ym = np.log(c["metal_removed_cm3"].to_numpy())
    mu_y, sd_y = ym.mean(), ym.std()
    kern = ConstantKernel(1.0, (0.1, 10)) * RBF([1.0, 1.0], (0.3, 10)) + WhiteKernel(0.1, (1e-3, 1))
    gp = GaussianProcessRegressor(kern, normalize_y=False, n_restarts_optimizer=10, random_state=0)
    gp.fit(Xm, (ym - mu_y) / sd_y)
    Gs = np.column_stack([(G[:, 0] - 0.75) / 0.75, (G[:, 1] - 0.25) / 0.25])
    mu, sd = gp.predict(Gs, return_std=True)
    mu_l, sd_l = mu * sd_y + mu_y, sd * sd_y
    best_obs = ym.max()
    z = (mu_l - best_obs) / np.maximum(sd_l, 1e-9)
    ei = (mu_l - best_obs) * norm.cdf(z) + sd_l * norm.pdf(z)          # expected improvement
    k_pred, k_ei = np.argmax(mu_l), np.argmax(ei)
    obs_best = c.loc[c["metal_removed_cm3"].idxmax()]
    bo_rows.append({
        "material": MAT[mat],
        "best_tested_setting": f"DOC {obs_best.DOC} mm, feed {obs_best.feed} mm/rev",
        "best_tested_metal_removed_cm3": round(float(obs_best.metal_removed_cm3), 1),
        "gp_predicted_best_setting": f"DOC {G[k_pred,0]:.2f} mm, feed {G[k_pred,1]:.3f} mm/rev",
        "gp_predicted_metal_removed_cm3": round(float(np.exp(mu_l[k_pred])), 1),
        "gp_95pct_range_cm3": f"{np.exp(mu_l[k_pred]-1.96*sd_l[k_pred]):.0f}-{np.exp(mu_l[k_pred]+1.96*sd_l[k_pred]):.0f}",
        "next_experiment_by_EI": f"DOC {G[k_ei,0]:.2f} mm, feed {G[k_ei,1]:.3f} mm/rev",
        "expected_improvement_log": round(float(ei[k_ei]), 3),
    })
    im = ax.contourf(grid_feed, grid_doc, np.exp(mu_l).reshape(len(grid_doc), len(grid_feed)), levels=14, cmap="viridis")
    fig.colorbar(im, ax=ax, label="Predicted metal removed per edge set (cm³)")
    ax.scatter(c["feed"], c["DOC"], c="white", edgecolor="k", s=40, label="tested")
    ax.scatter(G[k_ei, 1], G[k_ei, 0], marker="*", s=220, c="#ff7f0e", edgecolor="k", label="next test (EI)")
    ax.set(xlabel="Feed (mm/rev)", ylabel="Depth of cut (mm)", title=f"{MAT[mat].capitalize()}")
    ax.legend(fontsize=7, loc="lower right")
fig.suptitle("GP surrogate of metal removed before VB = 0.3 mm, and the next experiment to run")
fig.tight_layout(); fig.savefig(OUT / "gp_process_map.png", dpi=150); plt.close(fig)
pd.DataFrame(bo_rows).to_csv(OUT / "bayesian_optimisation.csv", index=False)

# ---------------- wear curves figure ----------------
fig, ax = plt.subplots(figsize=(7, 4))
for _, c in cases.iterrows():
    g = d[(d["case"] == c["case"])].dropna(subset=["VB"]).sort_values("time")
    ax.plot(g["time"], g["VB"], marker="o", ms=3, lw=1,
            color="#1a56b0" if c["material"] == 1 else "#c0392b", alpha=0.7)
ax.axhline(VB_LIMIT, color="k", ls="--", lw=0.8, label="VB = 0.3 mm limit")
ax.set(xlabel="Cutting time (min)", ylabel="Flank wear VB (mm)", title="Wear curves, 15 experiments (blue = cast iron, red = steel)")
ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(OUT / "wear_curves.png", dpi=150); plt.close(fig)

summary = {
    "cases_used": int(len(cases)), "runs_with_VB": int(len(runs)),
    "tool_life_min_by_case": cases.set_index("case")["tool_life_min"].round(1).to_dict(),
    "doe_R2": round(fit.rsquared, 3), "doe_effects": eff.round(3).to_dict("index"),
    "surrogate_cv": sur.round(4).to_dict("records"),
    "surrogate_top_features": fi.round(3).to_dict(),
    "bayesian_optimisation": bo_rows,
}
(OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
print(json.dumps(summary, indent=2, default=float))
print(anova.round(4))
