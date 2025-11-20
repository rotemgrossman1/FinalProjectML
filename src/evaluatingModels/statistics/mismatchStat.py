import pandas as pd
import numpy as np
from scipy.stats import mannwhitneyu
import matplotlib.pyplot as plt
import seaborn as sns

def pval_vs_rest(mis_df, metric='AUROC'):
    groups = sorted(mis_df['num_mismatch'].unique())
    results = []

    for g in groups:
        group_vals = mis_df[mis_df['num_mismatch'] == g][metric].dropna()
        rest_vals = mis_df[mis_df['num_mismatch'] != g][metric].dropna()
        
        if len(group_vals) == 0 or len(rest_vals) == 0:
            p_val = np.nan
        else:
            stat, p_val = mannwhitneyu(group_vals, rest_vals, alternative='two-sided')
        
        results.append({
            'mismatch_group': g,
            'mean_metric': group_vals.mean(),
            'median_metric': group_vals.median(),
            'count': len(group_vals),
            'p_value_vs_rest': p_val
        })

    return pd.DataFrame(results).sort_values(by='mean_metric', ascending=False)


import matplotlib.pyplot as plt
import seaborn as sns

def plot_mismatch_performance_summary(summary_df, metric='mean_metric', metric_name='AUROC'):
    """
    Plots the mismatch group performance and highlights statistical significance.
    
    Parameters:
    - summary_df: DataFrame with columns: mismatch_group, mean_metric, p_value_vs_rest
    - metric: which column to use for bar height ('mean_metric' or 'median_metric')
    - metric_name: label for the y-axis and title (e.g., 'AUROC' or 'AUPRC')
    """
    sns.set(style='whitegrid')
    fig, ax = plt.subplots(figsize=(8, 5))  # slightly smaller plot

    # Ensure sorting for visual clarity (mismatch 0 to 6)
    summary_df = summary_df.sort_values('mismatch_group')

    # Create barplot
    bars = ax.bar(summary_df['mismatch_group'].astype(str),
                  summary_df[metric],
                  color='cornflowerblue',
                  edgecolor='black',
                  width=0.6)  # thinner bars

    # Add p-value annotations above each bar
    for bar, p_val in zip(bars, summary_df['p_value_vs_rest']):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2,
                height + 0.01,
                f"p={p_val:.3f}",
                ha='center',
                va='bottom',
                fontsize=9)

    ax.set_xlabel("Mismatch Group", fontsize=12)
    ax.set_ylabel(f"Mean {metric_name}", fontsize=12)
    ax.set_title(f"Model Performance by Mismatch Group\n(p-value vs. rest — {metric_name})",
                 fontsize=14, pad=25)

    plt.tight_layout()
    plt.show()

# Example usage inside your main or wherever you want:

def main():
    mis_df = pd.read_excel("mismatch_sum.xlsx")
    
    # Compute stats and p-values for AUROC
    auroc_stats = pval_vs_rest(mis_df, metric='AUROC')
    print(auroc_stats)
    plot_mismatch_performance_summary(auroc_stats, metric='mean_metric', metric_name='AUROC')

    
    # Optionally do the same for AUPRC
    auprc_stats = pval_vs_rest(mis_df, metric='AUPRC')
    print(auprc_stats)
    plot_mismatch_performance_summary(auprc_stats, metric='mean_metric', metric_name='AUPRC')


if __name__ == "__main__":
    main()
