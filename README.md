# US Mortality Exploration Dashboard

An interactive dashboard for exploring age-adjusted death rates across US states from 1999 to 2017. You can compare states by cause of death, see how each state ranks nationally, and find states whose mortality trends looked similar to the state you selected.

Built with [Streamlit](https://streamlit.io) for a data science class project.

**Live app:** https://us-cause-of-death-dashboard.streamlit.app

## Features

- **Choropleth map** of the average age-adjusted death rate for the causes and years you choose. Click a state to select it.
- **Analysis report** for the selected state, covering each chosen cause:
  - its average age-adjusted death rate over the selected years
  - its national rank (1 = lowest death rate, out of 51 including DC)
  - the 3 states with the most similar profile for that period
- **Trajectory comparison plots** showing the selected state next to the 5 most similar state cohorts from any period in the data. Each matched cohort's line continues past its matching window, so you can see how a similar state trended afterwards.

## Controls

| Control | What it does |
|---|---|
| Cause checkboxes | Choose which causes of death to analyze (10 available) |
| Year range slider | Set the start and end year (1999–2017) |
| Selected State dropdown | Choose the state to analyze. Clicking the map does the same. |

## Data

`IseeDEADpeople.csv` holds annual deaths and age-adjusted death rates (per 100,000 people) for each US state and DC, from 1999 to 2017. The columns are `Year`, `113 Cause Name`, `Cause Name`, `State`, `Deaths` and `Age-adjusted Death Rate`. The file follows the format of the CDC/NCHS *Leading Causes of Death: United States* dataset.

Causes covered: Alzheimer's disease, cancer, CLRD (chronic lower respiratory diseases), diabetes, heart disease, influenza and pneumonia, kidney disease, stroke, suicide, and unintentional injuries. Rows for the national total ("United States") and for "All causes" are left out of the analysis.

## Methodology

### Report table: closest matches
For each cause, every state gets two numbers for the selected years:
1. **Average rate:** the mean age-adjusted death rate across the years.
2. **Relative change:** `(last year − first year) / first year`.

Both numbers are standardized (z-scores across states). The closest matches are the states with the smallest Euclidean distance to the selected state in that 2D space. A small distance means a similar death rate level *and* a similar direction of change.

### Trajectory plots: matches across time
The app builds a cohort for every state and every rolling 3-year window (for example "Ohio (2010-2012)"). Each cohort gets the same two numbers per cause (3-year average and relative change), standardized across all cohorts.

When you pick a range of 3 or more years, the **first 3 years** of your range are matched against every cohort from other states. The plot then shows:
- **Gold line:** the selected state over your whole range. The first 3 years are shaded grey because they are the part used for matching.
- **Dashed lines:** the 5 closest cohorts. Each one starts at its matched window and continues for as many years as your range has. A line stops early if the data ends first.

Ranges shorter than 3 years show a note in place of these plots.

## Files

| File | Purpose |
|---|---|
| `app.py` | The Streamlit app |
| `requirements.txt` | Python packages the app needs |
| `IseeDEADpeople.csv` | The dataset (must stay next to `app.py` with this exact name) |

The app goes to sleep after a period with no visitors. The next visitor clicks a button to wake it up, which takes about 30 seconds.

## Limitations

- Age-adjusted rates make states with different age structures comparable. They don't account for other differences between states, such as income or access to healthcare.
- "Similar" means close on two summary numbers (level and relative change). Two states can match on those and still have different year-to-year paths.
- The relative change only compares the first and last year of a window, so it ignores what happens in between.
- The data ends in 2017, so matched cohorts that start in 2015 or later have short lines.
