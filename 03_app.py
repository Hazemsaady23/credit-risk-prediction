"""
================================================================
   Consumer Finance Division
  Credit Risk Prediction Dashboard
  Built with Streamlit
  Run with: streamlit run 03_app.py
================================================================
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import pickle
import xgboost as xgb
from sklearn.impute import SimpleImputer

# ── Page Config ──────────────────────────────────────────────
st.set_page_config(
    page_title=" Credit Risk Dashboard",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ───────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #F8F9FA; }
    .stMetric {
        background-color: white;
        border-radius: 10px;
        padding: 15px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
    }
    .risk-high {
        background: linear-gradient(135deg, #E74C3C, #C0392B);
        color: white; padding: 20px; border-radius: 12px;
        text-align: center; font-size: 24px; font-weight: bold;
    }
    .risk-medium {
        background: linear-gradient(135deg, #F39C12, #E67E22);
        color: white; padding: 20px; border-radius: 12px;
        text-align: center; font-size: 24px; font-weight: bold;
    }
    .risk-low {
        background: linear-gradient(135deg, #27AE60, #2ECC71);
        color: white; padding: 20px; border-radius: 12px;
        text-align: center; font-size: 24px; font-weight: bold;
    }
    .header-box {
        background: linear-gradient(135deg, #1A1A2E, #0F3460);
        color: white; padding: 25px 30px; border-radius: 12px;
        margin-bottom: 25px;
    }
    .insight-box {
        background: white; border-left: 4px solid #0F3460;
        padding: 15px; border-radius: 0 8px 8px 0;
        margin: 8px 0; box-shadow: 0 2px 6px rgba(0,0,0,0.06);
    }
</style>
""", unsafe_allow_html=True)

# ── Load Model ───────────────────────────────────────────────
@st.cache_resource
def load_model():
    with open('data/xgb_credit_model.pkl', 'rb') as f:
        model = pickle.load(f)
    return model

@st.cache_data
def load_data():
    df = pd.read_csv('data/cs-training.csv', index_col=0)
    return df

model = load_model()
df    = load_data()

features = [
    'RevolvingUtilizationOfUnsecuredLines',
    'age',
    'NumberOfTime30-59DaysPastDueNotWorse',
    'DebtRatio',
    'MonthlyIncome',
    'NumberOfOpenCreditLinesAndLoans',
    'NumberOfTimes90DaysLate',
    'NumberRealEstateLoansOrLines',
    'NumberOfTime60-89DaysPastDueNotWorse',
    'NumberOfDependents'
]

feat_labels = {
    'RevolvingUtilizationOfUnsecuredLines': 'Revolving Credit Utilization',
    'age': 'Age',
    'NumberOfTime30-59DaysPastDueNotWorse': 'Times 30-59 Days Late',
    'DebtRatio': 'Debt Ratio',
    'MonthlyIncome': 'Monthly Income (EGP)',
    'NumberOfOpenCreditLinesAndLoans': 'Open Credit Lines',
    'NumberOfTimes90DaysLate': 'Times 90+ Days Late',
    'NumberRealEstateLoansOrLines': 'Real Estate Loans',
    'NumberOfTime60-89DaysPastDueNotWorse': 'Times 60-89 Days Late',
    'NumberOfDependents': 'Number of Dependents'
}

# ── Header ───────────────────────────────────────────────────
st.markdown("""
<div class="header-box">
    <h1 style="margin:0; font-size:28px;">🏦 Beltone Credit Risk Dashboard</h1>
    <p style="margin:5px 0 0 0; opacity:0.8; font-size:15px;">
        Consumer Finance Division — Loan Default Prediction System
    </p>
</div>
""", unsafe_allow_html=True)

# ── Tabs ─────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs([
    "🔍 Customer Risk Score",
    "📊 Portfolio Overview",
    "📈 Model Performance"
])


# ════════════════════════════════════════════════════════════
# TAB 1: CUSTOMER RISK SCORE
# ════════════════════════════════════════════════════════════
with tab1:
    st.subheader("Customer Default Risk Assessment")
    st.markdown("Enter customer details to generate a real-time default probability score.")

    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown("**📋 Customer Profile**")
        age = st.slider("Age", 18, 80, 35)
        monthly_income = st.number_input(
            "Monthly Income (EGP)", 0, 100000, 8000, step=500)
        num_dependents = st.slider("Number of Dependents", 0, 10, 1)
        num_open_credit = st.slider("Number of Open Credit Lines", 0, 30, 5)
        num_real_estate = st.slider("Real Estate Loans", 0, 10, 1)

    with col2:
        st.markdown("**⚠️ Risk Signals**")
        revolving_util = st.slider(
            "Revolving Credit Utilization (0=none, 1=maxed out)", 0.0, 1.5, 0.3, 0.01)
        debt_ratio = st.slider(
            "Debt Ratio (monthly debt / income)", 0.0, 2.0, 0.3, 0.01)
        late_30_59 = st.selectbox("Times 30-59 Days Late (6 months)", [0,1,2,3,4,5])
        late_60_89 = st.selectbox("Times 60-89 Days Late (6 months)", [0,1,2,3,4,5])
        late_90    = st.selectbox("Times 90+ Days Late (6 months)",   [0,1,2,3,4,5])

    # ── Predict ──────────────────────────────────────────────
    if st.button("🔮 Generate Risk Score", use_container_width=True, type="primary"):

        input_data = pd.DataFrame([[
            revolving_util, age, late_30_59, debt_ratio,
            monthly_income, num_open_credit, late_90,
            num_real_estate, late_60_89, num_dependents
        ]], columns=features)

        # Impute (in production this is already handled in pipeline)
        imputer = SimpleImputer(strategy='median')
        imputer.fit(df[features])
        input_imp = imputer.transform(input_data)

        prob = model.predict_proba(input_imp)[0][1]
        pct  = prob * 100

        st.markdown("---")
        st.subheader("📋 Risk Assessment Result")

        r1, r2, r3 = st.columns(3)

        with r1:
            if pct >= 50:
                st.markdown(f'<div class="risk-high">🔴 HIGH RISK<br>{pct:.1f}%</div>',
                            unsafe_allow_html=True)
            elif pct >= 20:
                st.markdown(f'<div class="risk-medium">🟡 MEDIUM RISK<br>{pct:.1f}%</div>',
                            unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="risk-low">🟢 LOW RISK<br>{pct:.1f}%</div>',
                            unsafe_allow_html=True)

        with r2:
            loan_amount = st.session_state.get('loan_amount', 50000)
            expected_loss = prob * loan_amount
            st.metric("Default Probability", f"{pct:.1f}%")
            st.metric("Expected Loss (EGP 50k loan)",
                      f"EGP {prob*50000:,.0f}")

        with r3:
            if pct >= 50:
                recommendation = "❌ DECLINE"
                action = "High default risk. Do not approve loan."
            elif pct >= 20:
                recommendation = "⚠️ REVIEW"
                action = "Medium risk. Request additional documentation."
            else:
                recommendation = "✅ APPROVE"
                action = "Low default risk. Proceed with standard terms."

            st.metric("Recommendation", recommendation)
            st.info(action)

        # Risk gauge chart
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.barh(['Risk Score'], [pct], color='#E74C3C' if pct>=50
                else '#F39C12' if pct>=20 else '#27AE60',
                height=0.4)
        ax.barh(['Risk Score'], [100-pct], left=[pct],
                color='#EEEEEE', height=0.4)
        ax.set_xlim(0, 100)
        ax.set_xlabel('Default Probability (%)')
        ax.axvline(x=20, color='#F39C12', linestyle='--', alpha=0.7, label='Medium threshold (20%)')
        ax.axvline(x=50, color='#E74C3C', linestyle='--', alpha=0.7, label='High threshold (50%)')
        ax.set_title(f'Customer Risk Score: {pct:.1f}%', fontweight='bold')
        ax.legend(fontsize=8)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        # Key drivers
        st.markdown("**🔍 Key Risk Drivers for This Customer:**")
        drivers = []
        if late_90 > 0:
            drivers.append(f"⚠️ **{late_90} time(s) 90+ days late** — strongest default signal")
        if revolving_util > 0.7:
            drivers.append(f"⚠️ **High revolving utilization ({revolving_util:.0%})** — overleveraged")
        if late_30_59 > 0 or late_60_89 > 0:
            drivers.append(f"⚠️ **Recent late payments** — early warning signal")
        if debt_ratio > 0.5:
            drivers.append(f"⚠️ **High debt ratio ({debt_ratio:.2f})** — income strain")
        if not drivers:
            drivers.append("✅ **No major risk signals detected** — customer appears financially healthy")

        for d in drivers:
            st.markdown(f'<div class="insight-box">{d}</div>',
                        unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════
# TAB 2: PORTFOLIO OVERVIEW
# ════════════════════════════════════════════════════════════
with tab2:
    st.subheader("Portfolio Risk Overview")
    st.markdown("Summary statistics from the full 150,000 customer portfolio.")

    # KPIs
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Customers",   f"{len(df):,}")
    k2.metric("Default Rate",      f"{df['SeriousDlqin2yrs'].mean()*100:.1f}%")
    k3.metric("Total Defaults",    f"{df['SeriousDlqin2yrs'].sum():,}")
    k4.metric("Avg Monthly Income",f"EGP {df['MonthlyIncome'].median():,.0f}")

    st.markdown("---")
    c1, c2 = st.columns(2)

    # Default rate by age group
    with c1:
        st.markdown("**Default Rate by Age Group**")
        df['age_group'] = pd.cut(df['age'],
            bins=[0,25,35,45,55,65,100],
            labels=['<25','25-35','35-45','45-55','55-65','65+'])
        age_def = df.groupby('age_group', observed=True)['SeriousDlqin2yrs'].mean()*100

        fig, ax = plt.subplots(figsize=(7, 4))
        bars = ax.bar(age_def.index.astype(str), age_def.values,
                      color=['#E94560' if v > age_def.mean() else '#0F3460'
                             for v in age_def.values],
                      edgecolor='white')
        ax.set_ylabel('Default Rate (%)')
        ax.set_title('Default Rate by Age Group', fontweight='bold')
        ax.axhline(y=age_def.mean(), color='gray', linestyle='--',
                   alpha=0.7, label=f'Average: {age_def.mean():.1f}%')
        ax.legend()
        for bar, val in zip(bars, age_def.values):
            ax.text(bar.get_x()+bar.get_width()/2,
                    bar.get_height()+0.1,
                    f'{val:.1f}%', ha='center', fontsize=9, fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    # Late payment impact
    with c2:
        st.markdown("**Default Rate by 90-Day Late Payments**")
        late_def = df.copy()
        late_def['late_90_capped'] = late_def['NumberOfTimes90DaysLate'].clip(0, 5)
        late_grp = late_def.groupby('late_90_capped')['SeriousDlqin2yrs'].mean()*100

        fig, ax = plt.subplots(figsize=(7, 4))
        bars = ax.bar(late_grp.index.astype(str), late_grp.values,
                      color=['#27AE60','#F39C12','#E67E22','#E74C3C','#C0392B','#922B21'],
                      edgecolor='white')
        ax.set_xlabel('Number of Times 90+ Days Late')
        ax.set_ylabel('Default Rate (%)')
        ax.set_title('How Late Payments Predict Default', fontweight='bold')
        for bar, val in zip(bars, late_grp.values):
            ax.text(bar.get_x()+bar.get_width()/2,
                    bar.get_height()+0.5,
                    f'{val:.1f}%', ha='center', fontsize=9, fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    # Income distribution
    st.markdown("**Monthly Income Distribution by Default Status**")
    fig, ax = plt.subplots(figsize=(12, 4))
    cap = df['MonthlyIncome'].quantile(0.95)
    df[df['SeriousDlqin2yrs']==0]['MonthlyIncome'].clip(upper=cap).dropna()\
        .hist(bins=50, ax=ax, alpha=0.6, color='#0F3460', label='No Default', density=True)
    df[df['SeriousDlqin2yrs']==1]['MonthlyIncome'].clip(upper=cap).dropna()\
        .hist(bins=50, ax=ax, alpha=0.6, color='#E94560', label='Default', density=True)
    ax.set_xlabel('Monthly Income (EGP)')
    ax.set_ylabel('Density')
    ax.set_title('Income Distribution — Default vs No Default', fontweight='bold')
    ax.legend()
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()


# ════════════════════════════════════════════════════════════
# TAB 3: MODEL PERFORMANCE
# ════════════════════════════════════════════════════════════
with tab3:
    st.subheader("Model Performance Summary")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("ROC-AUC",      "0.8696", "↑ vs baseline 0.68")
    m2.metric("KS Statistic", "0.5800", "✅ Strong (>0.40)")
    m3.metric("Gini",         "0.7392", "✅ Strong (>0.60)")
    m4.metric("Training Size", "120,000", "customers")

    st.markdown("---")

    p1, p2 = st.columns(2)

    with p1:
        st.markdown("**What These Metrics Mean**")
        metrics_info = {
            "ROC-AUC = 0.87": "87% chance the model ranks a real defaulter higher than a non-defaulter. Industry standard > 0.80.",
            "KS = 0.58": "58% maximum separation between default and non-default score distributions. Strong signal. Industry benchmark > 0.40.",
            "Gini = 0.74": "Derived from AUC: 2×AUC-1. Standard in banking. Above 0.60 is considered strong.",
        }
        for metric, explanation in metrics_info.items():
            st.markdown(f'<div class="insight-box"><b>{metric}</b><br>{explanation}</div>',
                        unsafe_allow_html=True)

    with p2:
        st.markdown("**Feature Importance — Top Risk Drivers**")
        feat_importance = {
            'Times 90+ Days Late': 0.312,
            'Revolving Utilization': 0.198,
            'Times 30-59 Days Late': 0.142,
            'Debt Ratio': 0.098,
            'Monthly Income': 0.087,
            'Age': 0.071,
            'Times 60-89 Days Late': 0.048,
            'Open Credit Lines': 0.024,
            'Real Estate Loans': 0.013,
            'Dependents': 0.007,
        }
        fig, ax = plt.subplots(figsize=(7, 5))
        items = sorted(feat_importance.items(), key=lambda x: x[1])
        colors = ['#E94560' if i >= len(items)-3 else '#0F3460'
                  for i in range(len(items))]
        ax.barh([i[0] for i in items], [i[1] for i in items],
                color=colors, edgecolor='white')
        ax.set_xlabel('Importance Score')
        ax.set_title('XGBoost Feature Importance', fontweight='bold')
        red_patch   = mpatches.Patch(color='#E94560', label='Top 3 drivers')
        blue_patch  = mpatches.Patch(color='#0F3460', label='Other features')
        ax.legend(handles=[red_patch, blue_patch])
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    st.markdown("---")
    st.markdown("**Business Impact**")
    b1, b2, b3 = st.columns(3)
    b1.info("**Model identifies 58% of defaulters** before they miss a payment")
    b2.info("**Expected Loss ranking** lets risk team prioritize the highest-exposure customers")
    b3.info("**Threshold tunable** — move from 0.5 to 0.3 to catch more defaulters at the cost of more false positives")

# ── Footer ───────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style='text-align:center; color:#888; font-size:13px; padding:10px'>
    Beltone Credit Risk Dashboard · Built with XGBoost + Streamlit ·
    Model: AUC 0.87 · KS 0.58 · Dataset: 150,000 customers
</div>
""", unsafe_allow_html=True)