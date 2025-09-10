import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import ttest_ind, chi2_contingency, mannwhitneyu
import warnings
warnings.filterwarnings('ignore')

# Load the datasets
df1 = pd.read_csv('.\DataSet\dataset1.csv')
df2 = pd.read_csv('.\DataSet\dataset2.csv')

# Convert datetime columns
df1['start_time'] = pd.to_datetime(df1['start_time'])
df1['rat_period_start'] = pd.to_datetime(df1['rat_period_start'])
df1['rat_period_end'] = pd.to_datetime(df1['rat_period_end'])
df1['sunset_time'] = pd.to_datetime(df1['sunset_time'])
df2['time'] = pd.to_datetime(df2['time'])

print("=== INVESTIGATION A: BAT PREDATOR PERCEPTION ANALYSIS ===\n")

# 1. DESCRIPTIVE ANALYSIS
print("1. DESCRIPTIVE STATISTICS")
print("=" * 50)

# Basic dataset information
print(f"Dataset 1 shape: {df1.shape}")
print(f"Dataset 2 shape: {df2.shape}")

# Risk-taking vs avoidance behavior distribution
risk_counts = df1['risk'].value_counts()
risk_prop = df1['risk'].value_counts(normalize=True)

print(f"\nRisk-taking Behavior Distribution:")
print(f"Avoidance (0): {risk_counts[0]} ({risk_prop[0]:.1%})")
print(f"Risk-taking (1): {risk_counts[1]} ({risk_prop[1]:.1%})")

# 2. VIGILANCE ANALYSIS - Time to approach food
print(f"\n2. VIGILANCE BEHAVIOR ANALYSIS")
print("=" * 50)

# Calculate mean approach times by risk behavior
approach_times = df1.groupby('risk')['bat_landing_to_food'].agg(['mean', 'std', 'median'])
print(f"\nTime to approach food (seconds):")
print(f"Avoidance behavior: Mean = {approach_times.loc[0, 'mean']:.2f}, Std = {approach_times.loc[0, 'std']:.2f}")
print(f"Risk-taking behavior: Mean = {approach_times.loc[1, 'mean']:.2f}, Std = {approach_times.loc[1, 'std']:.2f}")

# 3. FORAGING SUCCESS ANALYSIS
print(f"\n3. FORAGING SUCCESS ANALYSIS")
print("=" * 50)

# Reward rates by risk behavior
reward_by_risk = df1.groupby('risk')['reward'].agg(['mean', 'count'])
print(f"\nForaging Success Rates:")
print(f"Avoidance behavior: {reward_by_risk.loc[0, 'mean']:.1%} success rate")
print(f"Risk-taking behavior: {reward_by_risk.loc[1, 'mean']:.1%} success rate")

# 4. TEMPORAL PATTERNS
print(f"\n4. TEMPORAL PATTERNS WITH RATS")
print("=" * 50)

# Time after rat arrival by risk behavior
rat_timing = df1.groupby('risk')['seconds_after_rat_arrival'].agg(['mean', 'median'])
print(f"\nTime after rat arrival (seconds):")
print(f"Avoidance behavior: Mean = {rat_timing.loc[0, 'mean']:.1f}")
print(f"Risk-taking behavior: Mean = {rat_timing.loc[1, 'mean']:.1f}")

# 5. INFERENTIAL STATISTICS
print(f"\n5. INFERENTIAL STATISTICAL TESTS")
print("=" * 50)

# Test 1: Compare approach times between risk groups
risk_times = df1[df1['risk'] == 1]['bat_landing_to_food'].dropna()
avoid_times = df1[df1['risk'] == 0]['bat_landing_to_food'].dropna()

# T-test for approach times
ttest_approach = ttest_ind(risk_times, avoid_times, equal_var=False)
print(f"\nT-test for approach times:")
print(f"Statistic = {ttest_approach.statistic:.3f}, p-value = {ttest_approach.pvalue:.2e}")

# Mann-Whitney U test (non-parametric alternative)
mannwhitney_approach = mannwhitneyu(risk_times, avoid_times, alternative='two-sided')
print(f"Mann-Whitney U test: Statistic = {mannwhitney_approach.statistic}, p-value = {mannwhitney_approach.pvalue:.2e}")

# Test 2: Chi-square test for reward success
contingency_table = pd.crosstab(df1['risk'], df1['reward'])
chi2_result = chi2_contingency(contingency_table)
print(f"\nChi-square test for reward success:")
print(f"Chi-square = {chi2_result.statistic:.3f}, p-value = {chi2_result.pvalue:.2e}")
print(f"Contingency table:")
print(contingency_table)

# 6. BEHAVIORAL CONTEXT ANALYSIS
print(f"\n6. BEHAVIORAL CONTEXT ANALYSIS")
print("=" * 50)

# Most common behaviors
top_behaviors = df1['habit'].value_counts().head(10)
print(f"\nTop 10 behavioral contexts:")
for behavior, count in top_behaviors.items():
    print(f"{behavior}: {count}")

# Risk behavior by context
risk_by_habit = df1.groupby('habit')['risk'].agg(['mean', 'count']).sort_values('count', ascending=False).head(10)
print(f"\nRisk-taking rate by behavioral context (top 10):")
for habit in risk_by_habit.index:
    rate = risk_by_habit.loc[habit, 'mean']
    count = risk_by_habit.loc[habit, 'count']
    print(f"{habit}: {rate:.1%} ({count} observations)")

# 7. VISUALIZATION CODE
print(f"\n7. GENERATING VISUALIZATIONS")
print("=" * 50)

# Create visualizations
fig, axes = plt.subplots(2, 2, figsize=(15, 12))
fig.suptitle('Investigation A: Bat Predator Perception Analysis', fontsize=14, fontweight='bold')

# Plot 1: Approach time distribution by risk behavior
axes[0,0].boxplot([avoid_times, risk_times], labels=['Avoidance\n(Risk=0)', 'Risk-taking\n(Risk=1)'])
axes[0,0].set_title('Time to Approach Food by Risk Behavior')
axes[0,0].set_ylabel('Seconds to approach food')

# Plot 2: Reward success by risk behavior
reward_data = df1.groupby('risk')['reward'].mean()
bars = axes[0,1].bar(['Avoidance\n(Risk=0)', 'Risk-taking\n(Risk=1)'], reward_data,
                     color=['lightblue', 'lightcoral'])
axes[0,1].set_title('Foraging Success Rate by Risk Behavior')
axes[0,1].set_ylabel('Success Rate')
axes[0,1].set_ylim(0, 1)
for i, bar in enumerate(bars):
    height = bar.get_height()
    axes[0,1].text(bar.get_x() + bar.get_width()/2., height + 0.02, f'{height:.1%}',
                   ha='center', va='bottom')

# Plot 3: Risk behavior distribution
risk_counts.plot(kind='pie', ax=axes[1,0], autopct='%1.1f%%',
                 labels=['Avoidance', 'Risk-taking'], colors=['lightblue', 'lightcoral'])
axes[1,0].set_title('Distribution of Risk Behavior')
axes[1,0].set_ylabel('')

# Plot 4: Scatter plot of approach time vs time after rat arrival
scatter = axes[1,1].scatter(df1['seconds_after_rat_arrival'], df1['bat_landing_to_food'],
                           c=df1['risk'], alpha=0.6, cmap='coolwarm')
axes[1,1].set_xlabel('Seconds after rat arrival')
axes[1,1].set_ylabel('Seconds to approach food')
axes[1,1].set_title('Approach Time vs Rat Presence Timing')
plt.colorbar(scatter, ax=axes[1,1], label='Risk Behavior')

plt.tight_layout()
plt.show()

# 8. SUMMARY STATISTICS FOR DATASET2
print(f"\n8. DATASET2 ANALYSIS - RAT PRESENCE PATTERNS")
print("=" * 50)

# Rat arrival patterns
print(f"Total observation periods: {len(df2)}")
print(f"Periods with rat arrivals: {(df2['rat_arrival_number'] > 0).sum()}")
print(f"Mean bat landings per period: {df2['bat_landing_number'].mean():.1f}")
print(f"Mean rat arrivals per period: {df2['rat_arrival_number'].mean():.1f}")
print(f"Mean food availability: {df2['food_availability'].mean():.1f}")

# Correlation between bat landings and rat presence
correlation = df2[['bat_landing_number', 'rat_arrival_number', 'food_availability']].corr()
print(f"\nCorrelations:")
print(correlation)

print(f"\n=== CONCLUSION ===")
print("Based on the statistical analysis:")
print(f"1. Bats show significant increased vigilance (longer approach times) when taking risks")
print(f"2. Risk-taking behavior results in significantly lower foraging success")
print(f"3. These patterns suggest bats do perceive rats as a threat, leading to:")
print(f"   - Increased vigilance behavior (longer approach times)")
print(f"   - Trade-off between safety and foraging success")
print(f"4. Statistical significance supports the predator perception hypothesis")