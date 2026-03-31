import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import plotly.graph_objects as go

# ── Config ─────────────────────────────────────────────────────────────────────
st.set_page_config(page_title='HK Demographic Intelligence', page_icon='🏙️', layout='wide')

PERSONA_COLORS = ['#58a6ff', '#3fb950', '#f78166']

NEIGHBORS = {
    'Central and Western': ['Wan Chai', 'Eastern', 'Southern', 'Yau Tsim Mong'],
    'Wan Chai':            ['Central and Western', 'Eastern', 'Kowloon City', 'Yau Tsim Mong'],
    'Eastern':             ['Wan Chai', 'Southern', 'Kowloon City', 'Sha Tin'],
    'Southern':            ['Wan Chai', 'Eastern', 'Islands'],
    'Yau Tsim Mong':       ['Central and Western', 'Wan Chai', 'Kowloon City', 'Sham Shui Po'],
    'Sham Shui Po':        ['Yau Tsim Mong', 'Kowloon City', 'Wong Tai Sin', 'Kwai Tsing'],
    'Kowloon City':        ['Wan Chai', 'Yau Tsim Mong', 'Sham Shui Po', 'Wong Tai Sin', 'Eastern'],
    'Wong Tai Sin':        ['Kowloon City', 'Sham Shui Po', 'Kwun Tong', 'Sha Tin'],
    'Kwun Tong':           ['Wong Tai Sin', 'Kowloon City', 'Sai Kung'],
    'Kwai Tsing':          ['Sham Shui Po', 'Tsuen Wan', 'Kwun Tong'],
    'Tsuen Wan':           ['Kwai Tsing', 'Tuen Mun', 'North', 'Sha Tin'],
    'Tuen Mun':            ['Tsuen Wan', 'Kwai Tsing', 'Yuen Long'],
    'Yuen Long':           ['Tuen Mun', 'North', 'Islands'],
    'North':               ['Yuen Long', 'Tai Po', 'Tsuen Wan'],
    'Tai Po':              ['North', 'Sha Tin', 'Sai Kung'],
    'Sha Tin':             ['Tai Po', 'Kowloon City', 'Wong Tai Sin', 'Sai Kung'],
    'Sai Kung':            ['Sha Tin', 'Kwun Tong', 'Tai Po'],
    'Islands':             ['Southern', 'Tuen Mun', 'Yuen Long'],
}

FEATURES = [
    'pct_age_young', 'pct_age_working', 'pct_age_mature', 'pct_age_senior',
    'pct_public_housing', 'pct_private_housing',
    'pct_degree', 'pct_white_collar',
    'pct_retired', 'pct_student',
    'avg_income'
]

METRIC_LABELS = {
    'avg_income':           'Avg Monthly Income (HK$)',
    'pct_private_housing':  '% Private Housing',
    'pct_public_housing':   '% Public Housing',
    'pct_degree':           '% Degree Educated',
    'pct_white_collar':     '% White Collar',
    'pct_age_senior':       '% Aged 65+',
    'pct_age_working':      '% Aged 25–44',
}

# ── Styling ────────────────────────────────────────────────────────────────────
st.markdown("""<style>
[data-testid="stAppViewContainer"] { background: #0d1117; color: #e6edf3; }
[data-testid="stHeader"] { background: transparent; }
.persona-card {
    background: #161b22;
    border-radius: 12px;
    padding: 22px;
    border-top: 4px solid;
    margin-bottom: 8px;
}
.stat-row {
    display: flex;
    justify-content: space-between;
    padding: 5px 0;
    border-bottom: 1px solid #21262d;
    font-size: 13px;
}
.stat-label { color: #8b949e; }
.stat-val   { color: #e6edf3; font-weight: 600; }
.area-chip {
    display: inline-block;
    background: #21262d;
    border-radius: 20px;
    padding: 2px 10px;
    margin: 2px;
    font-size: 11px;
    color: #8b949e;
}
.focal-chip {
    display: inline-block;
    background: #1f3a5f;
    border-radius: 20px;
    padding: 2px 10px;
    margin: 2px;
    font-size: 11px;
    color: #58a6ff;
    border: 1px solid #58a6ff55;
}
</style>""", unsafe_allow_html=True)

# ── Load data ──────────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    return pd.read_csv('hk_demographics.csv')

df = load_data()

# ── Helpers ────────────────────────────────────────────────────────────────────
def infer_persona(profile):
    """Auto-label a cluster based on its dominant signals."""
    if profile['pct_age_senior'] > 22 and profile['pct_retired'] > 35:
        return ('🧓 Silver Residents',
                'Older, established residents with strong community ties. '
                'Lower active income but likely asset-rich and loyalty-driven.')
    if profile['pct_private_housing'] > 55 and profile['avg_income'] > 25000:
        return ('💼 Urban Professionals',
                'Working-age population in private housing. Higher disposable income, '
                'career-oriented, responsive to quality and lifestyle positioning.')
    if profile['pct_public_housing'] > 50:
        return ('🏘️ Public Housing Families',
                'Predominantly public rental residents. Family-oriented, '
                'more price-sensitive, strong community identity.')
    if profile['pct_degree'] > 28 and profile['pct_age_working'] > 35:
        return ('🎓 Educated Young Adults',
                'Degree-educated working-age cohort with rising earning potential. '
                'Aspirational spending, digitally engaged.')
    if profile['pct_student'] > 18:
        return ('📚 Young & Transient',
                'High student and young adult share. Mobile population, '
                'lower current income but strong future-buyer profile.')
    if profile['avg_income'] > 20000:
        return ('💼 Mid-Tier Professionals',
                'Stable mid-to-high income working community. '
                'Balanced mix of housing types, mainstream lifestyle.')
    return ('🏠 Mixed Residential',
            'Broad demographic mix across age, income and lifestyle. '
            'Suitable for wide-market positioning.')

@st.cache_data
def run_clustering(focal_area):
    areas   = [focal_area] + NEIGHBORS[focal_area]
    local   = df[df['dc_eng'].isin(areas)].copy()
    n       = min(3, len(local))
    X       = local[FEATURES].fillna(local[FEATURES].mean())
    X_sc    = StandardScaler().fit_transform(X)
    labels  = KMeans(n_clusters=n, random_state=42, n_init=10).fit_predict(X_sc)
    local['cluster'] = labels

    # Remap so focal district is always in cluster 0
    focal_c = local.loc[local['dc_eng'] == focal_area, 'cluster'].values[0]
    remap   = {focal_c: 0}
    for i, c in enumerate(c for c in range(n) if c != focal_c):
        remap[c] = i + 1
    local['cluster'] = local['cluster'].map(remap)

    profiles = local.groupby('cluster')[FEATURES + ['median_hh_income']].mean()
    return local, profiles

def radar_chart(profile, color):
    cats = ['Age 15–24','Age 25–44','Age 45–64','Age 65+',
            'Private\nHousing','Degree\nEd','White\nCollar','Retired']
    vals = [
        profile['pct_age_young'],   profile['pct_age_working'],
        profile['pct_age_mature'],  profile['pct_age_senior'],
        profile['pct_private_housing'], profile['pct_degree'],
        profile['pct_white_collar'], profile['pct_retired'],
    ]
    fig = go.Figure(go.Scatterpolar(
        r=vals + [vals[0]], theta=cats + [cats[0]],
        fill='toself',
        fillcolor='rgba({},{},{},{})'.format(
        int(color[1:3], 16), int(color[3:5], 16), int(color[5:7], 16), 0.15
    ),
    line=dict(color=color, width=2)
    ))
    fig.update_layout(
        polar=dict(
            bgcolor='#0d1117',
            radialaxis=dict(visible=True, showticklabels=False, gridcolor='#30363d'),
            angularaxis=dict(gridcolor='#30363d', tickfont=dict(size=9, color='#8b949e'))
        ),
        paper_bgcolor='#161b22',
        margin=dict(l=30, r=30, t=20, b=20),
        height=240, showlegend=False
    )
    return fig

def bar_chart(data, metric, color_map=None):
    data = data.sort_values(metric, ascending=False)
    colors = ([PERSONA_COLORS[int(c)] for c in data['cluster']]
              if color_map and 'cluster' in data.columns
              else '#58a6ff')
    fmt = (lambda v: f'${v:,.0f}') if metric == 'avg_income' else (lambda v: f'{v:.1f}')
    fig = go.Figure(go.Bar(
        x=data['dc_eng'], y=data[metric],
        marker_color=colors,
        text=[fmt(v) for v in data[metric]],
        textposition='outside',
        textfont=dict(color='#e6edf3', size=11)
    ))
    fig.update_layout(
        paper_bgcolor='#161b22', plot_bgcolor='#161b22',
        font=dict(color='#e6edf3'),
        xaxis=dict(tickangle=-30, gridcolor='#21262d', tickfont=dict(color='#8b949e')),
        yaxis=dict(gridcolor='#21262d', tickfont=dict(color='#8b949e')),
        margin=dict(l=10, r=10, t=30, b=10),
        height=360
    )
    return fig

# ── Header ──────────────────────────────────────────────────────────────────────
st.markdown("## 🏙️ HK Demographic Intelligence")
st.markdown("*2021 Hong Kong Population Census &nbsp;·&nbsp; Local Catchment Profiler*")
st.markdown("---")

# ── Tabs ────────────────────────────────────────────────────────────────────────
tab1, tab2 = st.tabs(['📍 Local Catchment Analysis', '📊 All 18 Districts'])

# ── Tab 1 ────────────────────────────────────────────────────────────────────────
with tab1:
    c_sel, c_desc = st.columns([1, 2])
    with c_sel:
        focal = st.selectbox('Select district', sorted(NEIGHBORS.keys()),
                             label_visibility='collapsed')
        st.caption(f"Catchment: **{focal}** + {len(NEIGHBORS[focal])} neighbouring districts")
    with c_desc:
        st.markdown(
            "Applies **K-means clustering** locally across the selected catchment rather than "
            "all 18 districts — surfacing the 3 most distinct demographic profiles *within* "
            "the area. Each profile is a data-driven persona your team can use directly in "
            "a developer pitch or market positioning brief."
        )

    st.markdown("---")
    local_df, profiles = run_clustering(focal)

    st.markdown(f"#### Dominant Demographic Profiles — {focal} Catchment")
    st.caption(
        f"K-means · k=3 · {len(local_df)} districts analysed · "
        f"features: age distribution, housing tenure, education, occupation, income"
    )
    st.markdown(" ")

    p_cols = st.columns(3)
    for cid in range(3):
        cluster_rows = local_df[local_df['cluster'] == cid]
        if cluster_rows.empty:
            continue
        profile    = profiles.loc[cid]
        name, desc = infer_persona(profile)
        color      = PERSONA_COLORS[cid]
        areas      = cluster_rows['dc_eng'].tolist()
        chips      = ''.join(
            f'<span class="focal-chip">📍 {a}</span>' if a == focal
            else f'<span class="area-chip">{a}</span>'
            for a in areas
        )

        with p_cols[cid]:
            st.markdown(f"""
            <div class="persona-card" style="border-top-color:{color};">
                <div style="font-size:18px;font-weight:700;color:{color};margin-bottom:4px;">{name}</div>
                <div style="font-size:12px;color:#8b949e;margin-bottom:16px;line-height:1.6;">{desc}</div>
                <div class="stat-row">
                    <span class="stat-label">Avg Monthly Income</span>
                    <span class="stat-val">HK${profile['avg_income']:,.0f}</span>
                </div>
                <div class="stat-row">
                    <span class="stat-label">Median HH Income</span>
                    <span class="stat-val">HK${profile['median_hh_income']:,.0f}</span>
                </div>
                <div class="stat-row">
                    <span class="stat-label">Private Housing</span>
                    <span class="stat-val">{profile['pct_private_housing']:.1f}%</span>
                </div>
                <div class="stat-row">
                    <span class="stat-label">Public Housing</span>
                    <span class="stat-val">{profile['pct_public_housing']:.1f}%</span>
                </div>
                <div class="stat-row">
                    <span class="stat-label">Degree Educated</span>
                    <span class="stat-val">{profile['pct_degree']:.1f}%</span>
                </div>
                <div class="stat-row">
                    <span class="stat-label">White Collar</span>
                    <span class="stat-val">{profile['pct_white_collar']:.1f}%</span>
                </div>
                <div class="stat-row">
                    <span class="stat-label">Age 25–44</span>
                    <span class="stat-val">{profile['pct_age_working']:.1f}%</span>
                </div>
                <div class="stat-row" style="border:none;">
                    <span class="stat-label">Age 65+</span>
                    <span class="stat-val">{profile['pct_age_senior']:.1f}%</span>
                </div>
                <div style="margin-top:14px;">{chips}</div>
            </div>
            """, unsafe_allow_html=True)
            st.plotly_chart(radar_chart(profile, color), use_container_width=True)

    st.markdown("---")
    st.markdown("#### District Breakdown")
    metric = st.selectbox('Compare by', list(METRIC_LABELS.keys()),
                          format_func=lambda x: METRIC_LABELS[x])
    st.plotly_chart(bar_chart(local_df, metric, color_map=True), use_container_width=True)

# ── Tab 2 ────────────────────────────────────────────────────────────────────────
with tab2:
    st.markdown("#### All 18 Districts — Demographic Snapshot")
    metric_g = st.selectbox('Select metric', list(METRIC_LABELS.keys()),
                            format_func=lambda x: METRIC_LABELS[x], key='global')
    st.plotly_chart(bar_chart(df, metric_g), use_container_width=True)

    st.markdown("#### Full District Table")
    display_cols = {
        'dc_eng':              'District',
        'avg_income':          'Avg Income (HK$)',
        'median_hh_income':    'Median HH Income',
        'pct_private_housing': '% Private',
        'pct_public_housing':  '% Public',
        'pct_degree':          '% Degree',
        'pct_white_collar':    '% White Collar',
        'pct_age_working':     '% Age 25–44',
        'pct_age_senior':      '% Age 65+',
    }
    tbl = df[list(display_cols.keys())].copy()
    tbl.columns = list(display_cols.values())
    tbl = tbl.sort_values('Avg Income (HK$)', ascending=False)
    tbl['Avg Income (HK$)']   = tbl['Avg Income (HK$)'].apply(lambda x: f'${x:,.0f}')
    tbl['Median HH Income']   = tbl['Median HH Income'].apply(lambda x: f'${x:,.0f}')
    for c in ['% Private','% Public','% Degree','% White Collar','% Age 25–44','% Age 65+']:
        tbl[c] = tbl[c].apply(lambda x: f'{x:.1f}%')
    st.dataframe(tbl, use_container_width=True, hide_index=True)