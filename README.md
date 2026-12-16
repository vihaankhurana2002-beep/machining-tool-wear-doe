# Milling tool wear: DOE, surrogate model and Bayesian optimisation (NASA data)

**Question:** in face milling, how do depth of cut, feed and work material change how long a tool edge lasts? Which setting gets the most metal cut per edge? And what should the next test be?

**Data:** the real [NASA Ames milling data set](https://data.nasa.gov/dataset/milling-wear) (Agogino & Goebel, NASA PCoE, doi:10.57702/gyktdj4m). It covers 16 experiments on a Matsuura MC-510V machining centre: 70 mm face mill, 6 KC710 inserts, 200 m/min. Flank wear (VB) was measured after each run, and six signals were logged at 250 Hz: spindle current AC/DC, table and spindle vibration, and table and spindle acoustic emission. The design is a 2³ full factorial with replicates: depth 0.75 / 1.5 mm, feed 0.25 / 0.5 mm/rev, material cast iron / stainless steel. Case 6 has only one run, so it is dropped, leaving 15 experiments and 145 wear measurements. `analysis.py` downloads a copy of the NASA files (14 MB) from a [Hugging Face mirror](https://huggingface.co/datasets/jonasmaltebecker/nasa_milling) on first run.

![Wear curves](results/wear_curves.png)

## 1. Tool life (time until VB = 0.3 mm)

The tool-life limit is VB = 0.3 mm, the usual flank-wear criterion (ISO 8688-1). Tool life is the time to reach it, interpolated between measurements. Life ranges from **4 min** (steel, 1.5 mm, 0.5 mm/rev) to **59 min** (cast iron, 0.75 mm, 0.25 mm/rev). See [`tool_life_by_case.csv`](results/tool_life_by_case.csv).

## 2. DOE: what drives tool life

The model is log(tool life) ~ main effects + two-way interactions on the coded factors, with an ANOVA. Model R² is 0.97, with 15 runs and 8 residual degrees of freedom.

| Factor (low → high) | Tool life multiplied by | p |
|---|---|---|
| Material: cast iron → steel | **0.23×** | <0.001 |
| Depth of cut: 0.75 → 1.5 mm | **0.51×** | <0.001 |
| Feed: 0.25 → 0.5 mm/rev | **0.78×** | 0.035 |
| Depth × feed | 1.24× | 0.07 |
| Feed × material, depth × material | n.s. | >0.1 |

![DOE effects](results/doe_effects.png)

Doubling the depth of cut halves tool life. Doubling the feed costs only about 22%. Because feed hurts tool life least, feed is the cheapest way to raise the removal rate.

## 3. What a tool edge actually delivers: metal removed before VB = 0.3 mm

Removal rate = feed × rpm × depth × width. Metal removed per edge set = removal rate × tool life.

- **Cast iron:** the most aggressive setting (1.5 mm, 0.5 mm/rev) removed about **1,265 cm³** per edge set, the average of its two runs. The gentlest setting (0.75 mm, 0.25 mm/rev) removed about **690 cm³**. Running fast gives **4× the removal rate and about 1.8× more metal per edge**. The shorter tool life is more than paid back.
- **Steel:** metal removed per edge is about the same across the whole window, 140–300 cm³, and the gap between replicates is as large as the gap between settings. So in steel, the faster setting cuts cycle time about 4× at little or no extra tool cost per part.

## 4. Surrogate model and next experiment (Bayesian optimisation)

**Gaussian-process surrogate.** A Gaussian process is fitted to log(metal removed) over feed and depth, separately for each material. It gives a prediction with uncertainty everywhere in the window. Expected improvement then picks the next test.

![GP process map](results/gp_process_map.png)

- **Cast iron:** the GP's best region is the high-feed, high-depth corner. Expected improvement points to **1.5 mm at about 0.44 mm/rev** as the next test, to check the plateau near the corner.
- **Steel:** the surface is almost flat, so the GP is honestly saying the settings don't matter much here.

In both materials the best point sits on the edge of the tested window. The real next step is a test **just beyond** it, at a higher feed, with tool breakage watched closely.

**Wear surrogate (VB of each run).** Grouped 5-fold cross-validation: whole experiments are held out, so the model is always tested on an experiment it has not seen.

| Model | MAE (mm) | R² |
|---|---|---|
| Settings + cutting time, ridge regression | 0.126 | 0.46 |
| **Settings + cutting time, boosted trees** | **0.083** | **0.77** |
| + sensor features (RMS, std, peak-to-peak of 6 signals) | 0.118 | 0.50 |
| + sensor change since the tool was new | 0.114 | 0.64 |

![Surrogate](results/surrogate_pred_vs_actual.png)

**Honest finding:** with only 15 experiments, the sensor signals did **not** improve wear prediction on unseen experiments. Raw signal levels mostly reflect the cutting settings. Expressing them as the change since the tool was new helps, but still trails the settings-plus-time model. A sensor-based wear monitor would need more runs per setting before it beats this simple baseline.

## Limits

- Only two levels per factor, and 15 experiments. The GP between the corners is an interpolation, not a measured process window.
- Cutting speed was fixed at 200 m/min, so speed effects can't be studied with this data.
- The removal rate assumes full engagement across the 70 mm cutter.

## Run it

```sh
pip install -r requirements.txt
python analysis.py          # downloads the data on first run, writes everything in results/
```

Python, pandas, scikit-learn, statsmodels, scipy and matplotlib. Built by Vihaan Khurana (NTU Mechanical Engineering).
