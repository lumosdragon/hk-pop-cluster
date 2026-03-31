import pandas as pd
import numpy as np

# The raw census CSV has 4 header rows:
#   Row 0: long English category names
#   Row 1: Chinese names
#   Row 2: English sub-names
#   Row 3: short codes (dc_eng, t_pop, etc.) ← we use this as header
# If your file is tab-separated, add sep='\t'
df = pd.read_csv('hk_census_raw.csv', header=3)

# Drop the land total summary row
df = df[df['dc_class'] != 'Z'].copy()
df = df[df['dc_class'].notna()].copy()

# Convert all data columns to numeric
for col in df.columns[4:]:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# ── Age distribution (% of total population) ─────────────────────────────────
df['pct_age_young']   = df['age_2'] / df['t_pop'] * 100   # 15–24
df['pct_age_working'] = df['age_3'] / df['t_pop'] * 100   # 25–44
df['pct_age_mature']  = df['age_4'] / df['t_pop'] * 100   # 45–64
df['pct_age_senior']  = df['age_5'] / df['t_pop'] * 100   # 65+

# ── Housing type (% of domestic households) ───────────────────────────────────
df['pct_public_housing']     = df['dh_pub'] / df['dh'] * 100
df['pct_subsidised_housing'] = df['dh_s']   / df['dh'] * 100
df['pct_private_housing']    = df['dh_pri'] / df['dh'] * 100

# ── Education (% of population aged 15+) ─────────────────────────────────────
pop_15plus = df['t_pop'] - df['age_1']
df['pct_degree']    = df['edu_deg'] / pop_15plus * 100
df['pct_higher_ed'] = (df['edu_deg'] + df['edu_sub'] + df['edu_dip']) / pop_15plus * 100

# ── Occupation (% of working population) ─────────────────────────────────────
df['pct_white_collar']  = (df['wp_a'] + df['wp_b'] + df['wp_c']) / df['t_wp'] * 100
df['pct_professional']  = df['wp_b'] / df['t_wp'] * 100

# ── Employment status (% of non-working population) ──────────────────────────
df['pct_retired']   = df['nwp_re'] / df['t_nwp'] * 100
df['pct_student']   = df['nwp_st'] / df['t_nwp'] * 100
df['pct_homemaker'] = df['nwp_hm'] / df['t_nwp'] * 100

# ── Household composition (% of domestic households) ─────────────────────────
df['pct_couple_family'] = df['dhc_2'] / df['dh'] * 100   # Couple + unmarried children
df['pct_single_parent'] = df['dhc_3'] / df['dh'] * 100   # Lone parent + children
df['pct_single_person'] = df['dhc_7'] / df['dh'] * 100   # One-person households
df['pct_couple_only']   = df['dhc_1'] / df['dh'] * 100   # Couple only (empty nesters)

# ── Weighted average income (excl. FDH and unpaid family workers) ─────────────
income_cols = ['mearn_xfdhfw_1','mearn_xfdhfw_2','mearn_xfdhfw_3',
               'mearn_xfdhfw_4','mearn_xfdhfw_5','mearn_xfdhfw_6','mearn_xfdhfw_7']
midpoints   = [3000, 8000, 15000, 25000, 35000, 50000, 75000]

def weighted_avg_income(row):
    vals = [row[c] for c in income_cols]
    total = sum(v for v in vals if pd.notna(v))
    if total == 0:
        return np.nan
    return sum(vals[i] * midpoints[i] for i in range(7) if pd.notna(vals[i])) / total

df['avg_income']         = df.apply(weighted_avg_income, axis=1)
df['median_hh_income']   = df['ma_hh']
df['median_work_income'] = df['t_mmearn_xfdh']

# ── Save ──────────────────────────────────────────────────────────────────────
out_cols = [
    'dc_eng', 'dc_chi', 't_pop',
    'pct_age_young', 'pct_age_working', 'pct_age_mature', 'pct_age_senior',
    'pct_public_housing', 'pct_subsidised_housing', 'pct_private_housing',
    'pct_degree', 'pct_higher_ed', 'pct_white_collar', 'pct_professional',
    'pct_retired', 'pct_student', 'pct_homemaker',
    'pct_couple_family', 'pct_single_parent', 'pct_single_person', 'pct_couple_only',
    'avg_income', 'median_hh_income', 'median_work_income'
]

df[out_cols].to_csv('hk_demographics.csv', index=False)
print(f"✓ Saved hk_demographics.csv — {len(df)} districts")
print()
print(df[['dc_eng','avg_income','median_hh_income',
          'pct_private_housing','pct_public_housing','pct_age_senior']].to_string(index=False))