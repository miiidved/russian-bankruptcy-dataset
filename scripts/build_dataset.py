"""
Builds the final financial-ratio dataset from raw RFSD statement extracts.

Input:  data/raw/financial_statements_{2021,2022,2023}.csv, data/raw/bankruptcy_labels.csv
Output: data/processed/russian_bankruptcy_dataset_raw_ratios.csv (columns are NOT
        renamed to V1..V63 here -- see data/processed/data_dictionary.csv for the mapping
        used in the published dataset)

Run from the repository root: python scripts/build_dataset.py
"""
import pandas as pd
import numpy as np
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parent.parent / 'data' / 'raw'
OUT_FILE = Path(__file__).resolve().parent.parent / 'data' / 'processed' / 'russian_bankruptcy_dataset_raw_ratios.csv'

RATIOS = ['TAT','ATD','DTR','ITD','L1','L2','L3',
          'ROA','ROE','ROS','ROI','LRR','WAR','LP',
          'DA','DE','FL','DIR','DCR','ACR','BL']

INDUSTRY_MAP = {'F': 'construction', 'C': 'manufacture'}


# ── Load ────────────────────────────────────────────────────────────────────

print("Loading data...")
df_r1  = pd.read_csv(RAW_DIR / 'financial_statements_2023.csv')
df_r2  = pd.read_csv(RAW_DIR / 'financial_statements_2022.csv')
df_r3  = pd.read_csv(RAW_DIR / 'financial_statements_2021.csv')
labels = pd.read_csv(RAW_DIR / 'bankruptcy_labels.csv')

print(f"  R-1: {df_r1.shape}, R-2: {df_r2.shape}, R-3: {df_r3.shape}")
print(f"  Labels: {len(labels)} | bankrupt: {labels['bankrupt'].sum()}")


# ── Helpers ─────────────────────────────────────────────────────────────────

def safe_div(num, denom, scale=1.0):
    """Division guarded against zero denominators and NaN."""
    n = pd.to_numeric(num, errors='coerce')
    d = pd.to_numeric(denom, errors='coerce')
    result = np.where((d == 0) | d.isna() | n.isna(), np.nan, (n * scale) / d)
    return pd.Series(result, index=n.index)


def get(df, name):
    """Returns a column as float, or a NaN series if the column is absent."""
    if name in df.columns:
        return pd.to_numeric(df[name], errors='coerce')
    return pd.Series(np.nan, index=df.index)


# ── Ratio calculation ──────────────────────────────────────────────────────

def compute_ratios(df):
    """
    Sign convention in RAS (Russian Accounting Standards): expense line items
    in the income statement are stored as negative numbers.
    Affected lines: line_2120 (cost of goods sold), line_2330 (interest paid).
    We take abs() so that denominators stay positive.
    """
    # ── Balance sheet ────────────────────────────────────────────────────────
    assets   = get(df, 'line_1600')               # Total Assets
    fixed_a  = get(df, 'line_1100')               # Fixed Assets
    inventory= get(df, 'line_1210')               # Inventory
    receiv   = get(df, 'line_1230')               # Receivables
    cash     = get(df, 'line_1250')               # Cash and cash equivalents
    other_ca = get(df, 'line_1260')               # Other current assets
    equity   = get(df, 'line_1300')               # Equity -- may be < 0
    lt_liab  = get(df, 'line_1400').fillna(0)     # Long-term liabilities
    lt_loans = get(df, 'line_1410').fillna(0)     # Long-term bank loans
    st_liab  = get(df, 'line_1500')               # Short-term liabilities (L_denom)
    st_loans = get(df, 'line_1510').fillna(0)     # Short-term bank loans

    total_liab = lt_liab + st_liab.fillna(0)      # All liabilities

    # ── Income statement ────────────────────────────────────────────────────
    revenue  = get(df, 'line_2110')               # Total Sales
    # line_2120 is stored as negative -> take abs()
    cogs     = get(df, 'line_2120').abs()         # Cost of Goods Sold (COGS)
    added_val= get(df, 'line_2100')               # Gross profit / Added Value
    op_prof  = get(df, 'line_2200')               # Operating Profit
    net_prof = get(df, 'line_2400')               # Net Profit
    # line_2330 is stored as negative -> take abs()
    interest = get(df, 'line_2330').abs()         # Interest paid

    # ── Employee data (Form 6) ──────────────────────────────────────────────
    employees= get(df, 'line_6100')
    employees= employees.where(employees > 0)     # Non-zero only

    # ── ACTIVITY ─────────────────────────────────────────────────────────────
    out = pd.DataFrame(index=df.index)
    out['inn'] = df['inn']

    # (1) TAT = Total Sales / Assets
    out['TAT'] = safe_div(revenue, assets)

    # (2) ATD = 365 * Assets / Total Sales
    out['ATD'] = safe_div(assets, revenue, scale=365)

    # (3) DTR = 365 * Receivables / Total Sales
    out['DTR'] = safe_div(receiv, revenue, scale=365)

    # (4) ITD = 365 * Inventory / COGS  (COGS taken as abs)
    out['ITD'] = safe_div(inventory, cogs, scale=365)

    # ── LIQUIDITY ─────────────────────────────────────────────────────────────
    # (6) L1 = Cash / Short-term Liabilities
    out['L1'] = safe_div(cash, st_liab)

    # (7) L2 = (Cash + Receivables + Other CA) / Short-term Liabilities
    out['L2'] = safe_div(cash.fillna(0) + receiv.fillna(0) + other_ca.fillna(0),
                         st_liab)

    # (8) L3 = (Cash + Receivables + Other CA + Inventory) / Short-term Liabilities
    out['L3'] = safe_div(cash.fillna(0) + receiv.fillna(0) +
                         other_ca.fillna(0) + inventory.fillna(0),
                         st_liab)

    # ── PROFITABILITY ─────────────────────────────────────────────────────────
    # (9)  ROA = Net Profit / Assets * 100
    out['ROA'] = safe_div(net_prof, assets, scale=100)

    # (10) ROE = Net Profit / Equity * 100  (Equity may be < 0 -- sign preserved)
    out['ROE'] = safe_div(net_prof, equity, scale=100)

    # (11) ROS = Operating Profit / Sales * 100
    out['ROS'] = safe_div(op_prof, revenue, scale=100)

    # (12) ROI = Net Profit / (Assets - Short-term Liabilities) * 100
    long_cap = assets - st_liab.fillna(0)
    out['ROI'] = safe_div(net_prof, long_cap, scale=100)

    # (13) LRR -- wage data not available in RAS statements
    out['LRR'] = np.nan

    # (14) WAR -- wage data not available in RAS statements
    out['WAR'] = np.nan

    # (15) LP = Added Value / Number of Employees
    out['LP'] = safe_div(added_val, employees)

    # ── SOLVENCY ──────────────────────────────────────────────────────────────
    # (16) DA = (Long-term Liab + Short-term Liab) / Assets * 100
    out['DA'] = safe_div(total_liab, assets, scale=100)

    # (17) DE = Total Debt / Equity * 100
    out['DE'] = safe_div(total_liab, equity, scale=100)

    # (18) FL = Assets / Equity
    out['FL'] = safe_div(assets, equity)

    # (19) DIR = Assets / Total Liabilities
    out['DIR'] = safe_div(assets, total_liab)

    # (20) DCR = Net Profit / Interest  (Interest taken as abs; principal excluded)
    out['DCR'] = safe_div(net_prof, interest)

    # (21) ACR = Total Assets / Fixed Assets
    #      (Equity + All Liabilities = Total Assets, per the balance sheet identity)
    out['ACR'] = safe_div(assets, fixed_a)

    # (22) BL = (LT Bank Loans + ST Bank Loans) / Total Liabilities * 100
    out['BL'] = safe_div(lt_loans + st_loans, total_liab, scale=100)

    return out.set_index('inn')


# ── Compute ratios for each year ──────────────────────────────────────────────

ratios_r1 = compute_ratios(df_r1)
ratios_r2 = compute_ratios(df_r2)
ratios_r3 = compute_ratios(df_r3)

ratios_r1.columns = [f"{r}_R1" for r in RATIOS]
ratios_r2.columns = [f"{r}_R2" for r in RATIOS]
ratios_r3.columns = [f"{r}_R3" for r in RATIOS]

# ── Assemble ────────────────────────────────────────────────────────────────────

meta = df_r1[['inn', 'okved_section']].copy()
meta = meta.merge(labels[['inn', 'bankrupt']], on='inn', how='left')
meta['bankrupt']        = meta['bankrupt'].fillna(0).astype(int)
meta['industry']        = meta['okved_section'].map(INDUSTRY_MAP).fillna('other')
meta['evaluation_year'] = 2024
meta['year_r1']         = 2023
meta['year_r2']         = 2022
meta['year_r3']         = 2021
meta = meta.set_index('inn')

dataset = pd.concat([ratios_r1, ratios_r2, ratios_r3,
                     meta[['bankrupt','industry','evaluation_year',
                            'year_r1','year_r2','year_r3']]], axis=1)
dataset = dataset.reset_index()

# ── Summary statistics ─────────────────────────────────────────────────────────

print(f"\n  Rows: {len(dataset)}, columns: {len(dataset.columns)}")
print(f"  Bankrupt: {dataset['bankrupt'].sum()} ({dataset['bankrupt'].mean()*100:.1f}%)")

print("\n── Descriptive statistics, R-1 ────────────────────────────────────────")
print(f"{'':8} {'Q25':>10} {'Median':>10} {'Q75':>10} {'Mean':>12} {'NaN%':>7}")
for r in RATIOS:
    c = f'{r}_R1'
    s = dataset[c].dropna()
    if len(s) == 0:
        print(f'{r:<8} {"no data":>10}')
        continue
    na = dataset[c].isna().mean()*100
    print(f'{r:<8} {s.quantile(.25):>10.2f} {s.median():>10.2f} {s.quantile(.75):>10.2f} {s.mean():>12.2f} {na:>6.1f}%')

print("\nSaving...")
dataset.to_csv(OUT_FILE, index=False)
print(f"Done -> {OUT_FILE}")
print("\nNote: columns here are named <ratio>_R1/_R2/_R3.")
print("In the published dataset (russian_bankruptcy_dataset.csv) they are renamed")
print("to V1..V63 -- see data/processed/data_dictionary.csv for the mapping.")

print("\n── Distribution ──────────────────────────────────────────────────────")
for ind in ['construction', 'manufacture']:
    sub = dataset[dataset['industry'] == ind]
    print(f"  {ind:<16} bankrupt={sub['bankrupt'].sum()}  active={(sub['bankrupt']==0).sum()}  total={len(sub)}")
