from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from scipy.spatial.distance import cdist

st.set_page_config(page_title="US Mortality Explorer", layout="wide")

STATE_TO_CODE = {
    'Alabama': 'AL', 'Alaska': 'AK', 'Arizona': 'AZ', 'Arkansas': 'AR', 'California': 'CA',
    'Colorado': 'CO', 'Connecticut': 'CT', 'Delaware': 'DE', 'District of Columbia': 'DC',
    'Florida': 'FL', 'Georgia': 'GA', 'Hawaii': 'HI', 'Idaho': 'ID', 'Illinois': 'IL',
    'Indiana': 'IN', 'Iowa': 'IA', 'Kansas': 'KS', 'Kentucky': 'KY', 'Louisiana': 'LA',
    'Maine': 'ME', 'Maryland': 'MD', 'Massachusetts': 'MA', 'Michigan': 'MI', 'Minnesota': 'MN',
    'Mississippi': 'MS', 'Missouri': 'MO', 'Montana': 'MT', 'Nebraska': 'NE', 'Nevada': 'NV',
    'New Hampshire': 'NH', 'New Jersey': 'NJ', 'New Mexico': 'NM', 'New York': 'NY',
    'North Carolina': 'NC', 'North Dakota': 'ND', 'Ohio': 'OH', 'Oklahoma': 'OK', 'Oregon': 'OR',
    'Pennsylvania': 'PA', 'Rhode Island': 'RI', 'South Carolina': 'SC', 'South Dakota': 'SD',
    'Tennessee': 'TN', 'Texas': 'TX', 'Utah': 'UT', 'Vermont': 'VT', 'Virginia': 'VA',
    'Washington': 'WA', 'West Virginia': 'WV', 'Wisconsin': 'WI', 'Wyoming': 'WY'
}
CODE_TO_STATE = {v: k for k, v in STATE_TO_CODE.items()}


# --- 1. Load data (cached so it only runs once per server start) ---
@st.cache_data
def load_data():
    csv_path = Path(__file__).resolve().parent / 'IseeDEADpeople.csv'
    raw = pd.read_csv(csv_path)
    clean_df = raw[raw['State'] != 'United States'].copy()
    pivoted_states = clean_df.pivot_table(
        index=['State', 'Year'], columns='Cause Name', values='Age-adjusted Death Rate'
    ).reset_index()
    return clean_df, pivoted_states


# --- 2. Multi-temporal standardized feature space (cached) ---
@st.cache_data
def build_feature_space(pivoted_states):
    causes_cols = [c for c in pivoted_states.columns if c not in ['State', 'Year', 'All causes']]
    years = sorted(pivoted_states['Year'].unique())
    records = []
    for i in range(len(years) - 2):
        window_years = years[i:i + 3]
        window_label = f"{window_years[0]}-{window_years[-1]}"
        for state in pivoted_states['State'].unique():
            state_df = pivoted_states[pivoted_states['State'] == state].set_index('Year')
            if all(yr in state_df.index for yr in window_years):
                record = {'State': state, 'Timeframe': window_label,
                          'Cohort_Label': f"{state} ({window_label})"}
                for cause in causes_cols:
                    record[f"{cause}_avg"] = state_df.loc[window_years, cause].mean()
                    y1 = state_df.loc[window_years[0], cause]
                    y3 = state_df.loc[window_years[-1], cause]
                    record[f"{cause}_pct_change"] = (y3 - y1) / y1 if y1 > 0 else 0.0
                records.append(record)
    mt_df = pd.DataFrame(records).set_index('Cohort_Label')
    feature_cols = [c for c in mt_df.columns if c not in ['State', 'Timeframe']]
    scaled = pd.DataFrame(StandardScaler().fit_transform(mt_df[feature_cols]),
                          index=mt_df.index, columns=feature_cols)
    return scaled


clean_df, pivoted_states = load_data()
multi_scaled_features = build_feature_space(pivoted_states)
all_years = sorted(clean_df['Year'].unique())
cause_names_only = [c for c in sorted(clean_df['Cause Name'].unique()) if c != 'All causes']
state_options = sorted(clean_df['State'].unique())


# --- 4. Ranks, rates and closest matches ---
def compute_dashboard_metrics(selected_state, chosen_causes, start_yr, end_yr):
    year_range = list(range(start_yr, end_yr + 1))
    report_records = []
    for cause in chosen_causes:
        cause_df = clean_df[(clean_df['Year'].isin(year_range)) & (clean_df['Cause Name'] == cause)]
        if cause_df.empty:
            continue
        pivot = cause_df.pivot_table(index='State', columns='Year', values='Age-adjusted Death Rate')
        if selected_state not in pivot.index:
            continue
        avg_profile = pivot.mean(axis=1)
        y1c, y3c = pivot.columns[0], pivot.columns[-1]
        pct_change = pivot.apply(lambda r: (r[y3c] - r[y1c]) / r[y1c] if r[y1c] > 0 else 0.0, axis=1)
        metrics_df = pd.DataFrame({'avg': avg_profile, 'pct_change': pct_change})
        state_rate = metrics_df.loc[selected_state, 'avg']
        state_rank = metrics_df['avg'].rank(ascending=True).loc[selected_state]

        scaled = pd.DataFrame(StandardScaler().fit_transform(metrics_df),
                              index=metrics_df.index, columns=['avg_scaled', 'pct_change_scaled'])
        distances = pd.Series(
            cdist(scaled, scaled.loc[[selected_state]], metric='euclidean').flatten(),
            index=scaled.index).sort_values()
        closest = distances[distances.index != selected_state].head(3)
        closest_list = [f"{s} (Avg Rate: {metrics_df.loc[s, 'avg']:.1f}, {100/(1 + d):.1f}% similar)"
                        for s, d in closest.items()]
        report_records.append({
            'Cause': cause,
            'Averaged Profile Rate': f"{state_rate:.1f}",
            'National Rank (Healthiest First)': f"Rank {int(state_rank)} of {len(metrics_df)}",
            'Closest 3 Trajectory Matches (2D Space)': ", ".join(closest_list),
        })
    return pd.DataFrame(report_records)



def on_map_select():
    """"""
    sel = st.session_state.get("map")
    points = sel.selection.points if sel and sel.selection else []
    if not points:
        return
    pt = points[0]
    code = pt.get("location")
    if code is None:  # fall back to the point's position in the map data
        idx = next((pt.get(k) for k in ("point_index", "point_number", "pointIndex", "pointNumber")
                    if pt.get(k) is not None), None)
        codes = st.session_state.get("map_codes", [])
        if idx is not None and 0 <= int(idx) < len(codes):
            code = codes[int(idx)]
    clicked = CODE_TO_STATE.get(code)
    if clicked:
        st.session_state.selected_state = clicked

# --- 3. Controls ---
st.title("US Cause of Death Analysis Dashboard")

if 'selected_state' not in st.session_state:
    st.session_state.selected_state = 'Ohio'

st.markdown("**Choose Causes of Death to Analyze:**")
check_cols = st.columns(2)
chosen_causes = []
for i, c in enumerate(cause_names_only):
    default = c in ['Unintentional injuries', 'Heart disease', 'Cancer']
    if check_cols[i % 2].checkbox(c, value=default, key=f"cause_{c}"):
        chosen_causes.append(c)

start_yr, end_yr = st.slider("Year range", min_value=int(min(all_years)), max_value=int(max(all_years)),
                             value=(2015, 2017), step=1)
selected_state = st.selectbox("Selected State:", state_options, key='selected_state')

if not chosen_causes:
    st.error("Please check at least one cause of death above to generate the dashboard.")
    st.stop()

# --- 5a. Map ---
year_range = list(range(start_yr, end_yr + 1))
map_slice = clean_df[(clean_df['Year'].isin(year_range)) & (clean_df['Cause Name'].isin(chosen_causes))]
map_avg = map_slice.groupby('State')['Age-adjusted Death Rate'].mean().reset_index()
map_avg['Code'] = map_avg['State'].map(STATE_TO_CODE)
st.session_state.map_codes = list(map_avg['Code'])

fig_map = go.Figure(go.Choropleth(
    locations=map_avg['Code'], z=map_avg['Age-adjusted Death Rate'], locationmode='USA-states',
    colorscale='Spectral_r', colorbar_title="Avg Death Rate", text=map_avg['State'], hoverinfo='text+z'))
fig_map.update_layout(
    title=f"Averaged Age-Adjusted Death Rate ({start_yr}-{end_yr})<br>",
    geo_scope='usa', margin=dict(l=0, r=0, b=0, t=60), height=500, clickmode='event+select')

st.subheader("")
st.plotly_chart(fig_map, width='stretch', on_select=on_map_select,
                selection_mode="points", key="map")

# --- 5b. Report ---
st.markdown(
    f"""<div style='background-color:#f7f9fa; padding:15px; border-radius:8px; margin-top:20px; border-left:0px solid crimson;'>
    <h4 style='margin-top:0; color:crimson;'>Detailed Analysis Report: <b>{selected_state}</b> ({start_yr} - {end_yr})</h4>
    <p style='color:#333'>Most similar states by death rate and trend for all selected causes.</p>
    </div>""", unsafe_allow_html=True)

report_df = compute_dashboard_metrics(selected_state, chosen_causes, start_yr, end_yr)
if not report_df.empty:
    st.dataframe(report_df, hide_index=True, width='stretch')
else:
    st.info("No metrics available for chosen selections.")

# --- 5c. Trajectory comparison plots ---
st.subheader(f"Chronological Trajectory Comparison: {selected_state} vs. Top 5 Closest Global Matches Per Cause")

MATCH_LEN = 3
if len(year_range) < MATCH_LEN:
    st.info("Pick a year range of at least 3 years to see the closest-match trajectories. "
            "Matches are found on the first 3 years of your range.")
    st.stop()

match_years = year_range[:MATCH_LEN]
target_cohort_str = f"{selected_state} ({match_years[0]}-{match_years[-1]})"
n_years = len(year_range)
st.caption(f"Matches are found on {selected_state}'s first 3 years ({match_years[0]}-{match_years[-1]})"
           f". Each matched state's line continues for the same number of years after its own "
           f"matched window, so you can see how a similar state trended afterwards.")

num_plots = len(chosen_causes)
ncols = 3
nrows = int(np.ceil(num_plots / ncols))
fig, axes = plt.subplots(nrows, ncols, figsize=(15, 4 * nrows))
axes_flat = np.array(axes).flatten()

for idx, cause in enumerate(chosen_causes):
    ax = axes_flat[idx]
    cause_feature_cols = [f"{cause}_avg", f"{cause}_pct_change"]
    top_5_matches = pd.Series(dtype=float)
    if (all(col in multi_scaled_features.columns for col in cause_feature_cols)
            and target_cohort_str in multi_scaled_features.index):
        cause_scaled = multi_scaled_features[cause_feature_cols].dropna()
        if target_cohort_str in cause_scaled.index:
            distances = pd.Series(
                cdist(cause_scaled, cause_scaled.loc[[target_cohort_str]], metric='euclidean').flatten(),
                index=cause_scaled.index).sort_values()
            # Exclude any window from the selected state itself
            other = distances[~distances.index.str.startswith(selected_state + " (")]
            top_5_matches = other.head(5)

    ax.axvspan(-0.3, MATCH_LEN - 1 + 0.3, color='lightgrey', alpha=0.35, zorder=0)

    state_traj = pivoted_states[(pivoted_states['State'] == selected_state) &
                                (pivoted_states['Year'].isin(year_range))].sort_values('Year')
    ax.plot([year_range.index(y) for y in state_traj['Year']], state_traj[cause].values, marker='o',
            color='gold', linewidth=4, zorder=5, label=f'{selected_state} ({start_yr}-{end_yr})')

    colors = sns.color_palette('viridis', max(len(top_5_matches), 1))
    for m_idx, (cohort_name, dist) in enumerate(top_5_matches.items()):
        state_part = cohort_name.split(' (')[0]
        m_start = int(cohort_name.split(' (')[1].split('-')[0])
        m_years = list(range(m_start, m_start + n_years))  # matched window + the years after it
        cohort_traj = pivoted_states[(pivoted_states['State'] == state_part) &
                                     (pivoted_states['Year'].isin(m_years))].sort_values('Year')
        x = [y - m_start for y in cohort_traj['Year']]
        last_yr = int(cohort_traj['Year'].max())
        ax.plot(x, cohort_traj[cause].values, marker='s', linestyle='--', color=colors[m_idx],
                linewidth=1.5, alpha=0.85, label=f"{state_part} ({m_start}-{last_yr}): {100/(1 + dist):.1f}% similar")

    if top_5_matches.empty:
        ax.text(0.5, 0.02, "No match data for this cause", transform=ax.transAxes,
                ha='center', fontsize=8, color='grey')

    ax.set_title(cause, fontsize=11, fontweight='bold')
    ax.set_xticks(range(n_years))
    ax.set_xticklabels([f'Yr {i + 1}' for i in range(n_years)], fontsize=9)
    ax.set_ylabel('Age-adjusted Rate', fontsize=9)
    ax.grid(True, linestyle=':', alpha=0.6)
    ax.legend(loc='best', fontsize=7)

for i in range(num_plots, len(axes_flat)):
    fig.delaxes(axes_flat[i])

plt.tight_layout()
st.pyplot(fig)
