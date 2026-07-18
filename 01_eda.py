"""
================================================================
   CREDIT RISK PROJECT
  STEP 1: Exploratory Data Analysis (EDA)
  Dataset: Give Me Some Credit — 150,000 loan customers
================================================================
"""

# ── CELL 1: Imports ──────────────────────────────────────────
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

print("Libraries loaded ✅")


# ── CELL 2: Load Data ────────────────────────────────────────
df = pd.read_csv('data/cs-training.csv', index_col=0)

print("Shape:", df.shape)
print("\nFirst 3 rows:")
df.head(3)


# ── CELL 3: Basic Info ───────────────────────────────────────
print("=" * 50)
print("COLUMN NAMES & TYPES")
print("=" * 50)
print(df.dtypes)

print("\n" + "=" * 50)
print("MISSING VALUES")
print("=" * 50)
missing = df.isnull().sum()
missing_pct = (missing / len(df) * 100).round(2)
missing_df = pd.DataFrame({
    'Missing Count': missing,
    'Missing %': missing_pct
}).sort_values('Missing %', ascending=False)
print(missing_df[missing_df['Missing Count'] > 0])


# ── CELL 4: Target Variable ──────────────────────────────────
print("=" * 50)
print("TARGET VARIABLE: SeriousDlqin2yrs")
print("=" * 50)
target_counts = df['SeriousDlqin2yrs'].value_counts()
target_pct    = df['SeriousDlqin2yrs'].value_counts(normalize=True) * 100

print(f"No Default (0): {target_counts[0]:,} ({target_pct[0]:.1f}%)")
print(f"Default    (1): {target_counts[1]:,} ({target_pct[1]:.1f}%)")
print(f"\n⚠️  Class imbalance ratio: {target_counts[0]/target_counts[1]:.1f}:1")

# Plot
fig, ax = plt.subplots(figsize=(6, 4))
bars = ax.bar(['No Default', 'Default'],
               target_counts.values,
               color=['#2ECC71', '#E74C3C'],
               edgecolor='white', linewidth=1.5)
ax.set_title('Target Variable Distribution', fontsize=14, fontweight='bold', pad=15)
ax.set_ylabel('Count')
for bar, count, pct in zip(bars, target_counts.values, target_pct.values):
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + 500,
            f'{count:,}\n({pct:.1f}%)',
            ha='center', fontsize=11, fontweight='bold')
plt.tight_layout()
plt.savefig('data/target_distribution.png', dpi=150)
plt.show()
print("Plot saved ✅")


# ── CELL 5: Statistical Summary ──────────────────────────────
print("=" * 50)
print("STATISTICAL SUMMARY")
print("=" * 50)
df.describe().round(2)


# ── CELL 6: Feature Distributions ───────────────────────────
features_to_plot = [
    'RevolvingUtilizationOfUnsecuredLines',
    'age',
    'DebtRatio',
    'MonthlyIncome',
    'NumberOfOpenCreditLinesAndLoans',
    'NumberOfTimes90DaysLate'
]

fig, axes = plt.subplots(2, 3, figsize=(15, 8))
axes = axes.flatten()

for i, col in enumerate(features_to_plot):
    # Cap at 99th percentile for readability
    cap = df[col].quantile(0.99)
    data = df[col].clip(upper=cap).dropna()
    axes[i].hist(data, bins=40, color='#0F3460', alpha=0.7, edgecolor='white')
    axes[i].set_title(col, fontsize=10, fontweight='bold')
    axes[i].set_xlabel('Value')
    axes[i].set_ylabel('Count')

plt.suptitle('Feature Distributions (capped at 99th percentile)',
             fontsize=13, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('data/feature_distributions.png', dpi=150)
plt.show()
print("Plot saved ✅")


# ── CELL 7: Default Rate by Age Group ───────────────────────
df['age_group'] = pd.cut(df['age'],
                          bins=[0, 25, 35, 45, 55, 65, 100],
                          labels=['<25', '25-35', '35-45', '45-55', '55-65', '65+'])

age_default = df.groupby('age_group')['SeriousDlqin2yrs'].mean() * 100

fig, ax = plt.subplots(figsize=(8, 4))
bars = ax.bar(age_default.index.astype(str),
               age_default.values,
               color='#E94560', edgecolor='white', linewidth=1.5)
ax.set_title('Default Rate by Age Group', fontsize=14, fontweight='bold', pad=15)
ax.set_xlabel('Age Group')
ax.set_ylabel('Default Rate (%)')
for bar, val in zip(bars, age_default.values):
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + 0.1,
            f'{val:.1f}%',
            ha='center', fontsize=10, fontweight='bold')
plt.tight_layout()
plt.savefig('data/default_by_age.png', dpi=150)
plt.show()
print("Plot saved ✅")


# ── CELL 8: Correlation Heatmap ──────────────────────────────
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
numeric_cols = [c for c in numeric_cols if c != 'age_group']

fig, ax = plt.subplots(figsize=(12, 8))
corr = df[numeric_cols].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))

sns.heatmap(corr,
            mask=mask,
            annot=True,
            fmt='.2f',
            cmap='RdBu_r',
            center=0,
            square=True,
            linewidths=0.5,
            ax=ax,
            annot_kws={"size": 8})

ax.set_title('Feature Correlation Matrix', fontsize=14, fontweight='bold', pad=15)
plt.tight_layout()
plt.savefig('data/correlation_heatmap.png', dpi=150)
plt.show()
print("Plot saved ✅")


# ── CELL 9: Default Rate by Late Payments ───────────────────
late_cols = [
    'NumberOfTime30-59DaysPastDueNotWorse',
    'NumberOfTime60-89DaysPastDueNotWorse',
    'NumberOfTimes90DaysLate'
]

print("=" * 50)
print("DEFAULT RATE BY LATE PAYMENT HISTORY")
print("=" * 50)
for col in late_cols:
    capped = df[col].clip(upper=5)
    rate = df.groupby(capped)['SeriousDlqin2yrs'].mean() * 100
    print(f"\n{col}:")
    print(rate.round(1).to_string())


# ── CELL 10: Key Insights Summary ───────────────────────────
print()
print("=" * 60)
print("KEY EDA INSIGHTS — BELTONE CREDIT RISK PROJECT")
print("=" * 60)
print(f"""
1. DATASET SIZE:     {len(df):,} customers | {df.shape[1]} features

2. CLASS IMBALANCE:  {target_pct[1]:.1f}% default rate
                     Ratio {target_counts[0]/target_counts[1]:.0f}:1 (non-default:default)
                     ⚠️  Must use class_weight or scale_pos_weight

3. MISSING VALUES:
   - MonthlyIncome:  {missing_pct['MonthlyIncome']:.1f}% missing → impute with median
   - NumberOfDependents: {missing_pct['NumberOfDependents']:.1f}% missing → impute with median

4. KEY RISK SIGNALS:
   - Late payments (30/60/90 days) strongly predict default
   - High revolving credit utilization = higher risk
   - Younger customers (<35) default more than middle-aged

5. OUTLIERS:
   - MonthlyIncome has extreme outliers → cap at 99th percentile
   - RevolvingUtilization > 1.0 exists → needs capping

6. NEXT STEP:
   → Run 02_model.py to build XGBoost + evaluate with AUC/KS
""")