import pandas as pd
from scipy.stats import wilcoxon
import math
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def createVecsRunTest(mis1, mis2, guide1, guide2):
    match_cols = mis1.columns.difference(['AUROC', 'AUPRC']).tolist()

    vRoc1, vPrc1, vRoc2, vPrc2 = [], [], [], []

    for _, row1 in mis1.iterrows():
        cond = (mis2[match_cols] == row1[match_cols].values).all(axis=1)
        matched = mis2[cond]
        if not matched.empty:
            row2 = matched.iloc[0]
            vRoc1.append(row1['AUROC'])
            vPrc1.append(row1['AUPRC'])
            vRoc2.append(row2['AUROC'])
            vPrc2.append(row2['AUPRC'])

    match_cols = guide1.columns.difference(['AUROC', 'AUPRC']).tolist()
    for _, rowA in guide1.iterrows():
        cond = (guide2[match_cols] == rowA[match_cols].values).all(axis=1)
        matched = guide2[cond]
        if not matched.empty:
            rowB = matched.iloc[0]
            if np.isnan(rowA['AUROC']) or np.isnan(rowB['AUROC']):
                continue
            vRoc1.append(rowA['AUROC'])
            vPrc1.append(rowA['AUPRC'])
            vRoc2.append(rowB['AUROC'])
            vPrc2.append(rowB['AUPRC'])
    statRoc, p_valueRoc = wilcoxon(vRoc1, vRoc2)
    statPrc, p_valuePRC = wilcoxon(vPrc1, vPrc2)

    # Calculate means and medians for both groups
    stats = {
        'roc': {
            'group1_mean': np.mean(vRoc1),
            'group1_median': np.median(vRoc1),
            'group2_mean': np.mean(vRoc2),
            'group2_median': np.median(vRoc2),
            'wilcoxon_stat': statRoc,
            'p_value': p_valueRoc,
        },
        'prc': {
            'group1_mean': np.mean(vPrc1),
            'group1_median': np.median(vPrc1),
            'group2_mean': np.mean(vPrc2),
            'group2_median': np.median(vPrc2),
            'wilcoxon_stat': statPrc,
            'p_value': p_valuePRC,
        }
    }
        # Additional statistic: proportion of group1 > group2 (directional win percentage)
    def win_percent(v1, v2):
        win_count = sum(a > b for a, b in zip(v1, v2))
        total = len(v1)
        percent = (win_count / total) * 100
        if win_count < total / 2:
            percent = -((total - win_count) / total) * 100
        return percent

    stats['roc']['win_percent'] = win_percent(vRoc1, vRoc2)
    stats['prc']['win_percent'] = win_percent(vPrc1, vPrc2)


    return stats
def checkBalance(mis_df, guide_df):

    # seperate data frames to balanced and unbalanced groups
    mis_balanced = mis_df[mis_df['Isbalanced'] == 'balanced'].drop(columns=['Isbalanced'])
    mis_unbalanced = mis_df[mis_df['Isbalanced'] == 'unbalanced'].drop(columns=['Isbalanced'])

    guide_balanced = guide_df[guide_df['Isbalanced'] == 'balanced'].drop(columns=['Isbalanced'])
    guide_unbalanced = guide_df[guide_df['Isbalanced'] == 'unbalanced'].drop(columns=['Isbalanced'])
    pVal = createVecsRunTest(mis_balanced, mis_unbalanced, guide_balanced, guide_unbalanced)
    return pVal




def checkFeatures(mis_df, guide_df):
     # seperate data frames to features and no-features groups
    mis_features = mis_df[mis_df['ISfeatures'] == 'features'].drop(columns=['ISfeatures'])
    mis_no_features = mis_df[mis_df['ISfeatures'] == 'no-features'].drop(columns=['ISfeatures'])

    guide_features = guide_df[guide_df['ISfeatures'] == 'features'].drop(columns=['ISfeatures'])
    guide_no_features = guide_df[guide_df['ISfeatures'] == 'no-features'].drop(columns=['ISfeatures'])
    pVal = createVecsRunTest(mis_features, mis_no_features, guide_features, guide_no_features)
    return pVal
    

def checkNumMismatch(mis_df):
      # seperate data frames to 1 and 2 groups
    mis_0 = mis_df[mis_df['num_mismatch'] == 0].drop(columns=['num_mismatch'])
    mis_1 = mis_df[mis_df['num_mismatch'] == 1].drop(columns=['num_mismatch'])
    mis_2 = mis_df[mis_df['num_mismatch'] == 2].drop(columns=['num_mismatch'])
    mis_3 = mis_df[mis_df['num_mismatch'] == 3].drop(columns=['num_mismatch'])
    mis_4 = mis_df[mis_df['num_mismatch'] == 4].drop(columns=['num_mismatch'])
    mis_5 = mis_df[mis_df['num_mismatch'] == 5].drop(columns=['num_mismatch'])
    mis_6 = mis_df[mis_df['num_mismatch'] == 6].drop(columns=['num_mismatch'])





def plot_results(results, stat_to_plot='mean'):
    import matplotlib.pyplot as plt
    import seaborn as sns
    import numpy as np

    sns.set(style='whitegrid')
    fig, ax = plt.subplots(figsize=(10, 6))

    bar_width = 0.15  # thinner bars
    x_base = np.arange(len(results))

    labels = []
    heights = {'AUROC-G1': [], 'AUROC-G2': [], 'AUPRC-G1': [], 'AUPRC-G2': []}
    annotations = []

    for label, stat_dict in results:
        labels.append(label)
        roc = stat_dict['roc']
        prc = stat_dict['prc']

        if stat_to_plot == 'mean':
            heights['AUROC-G1'].append(roc['group1_mean'])
            heights['AUROC-G2'].append(roc['group2_mean'])
            heights['AUPRC-G1'].append(prc['group1_mean'])
            heights['AUPRC-G2'].append(prc['group2_mean'])
        else:
            heights['AUROC-G1'].append(roc['group1_median'])
            heights['AUROC-G2'].append(roc['group2_median'])
            heights['AUPRC-G1'].append(prc['group1_median'])
            heights['AUPRC-G2'].append(prc['group2_median'])

        annotations.append({
            'roc': f"S={roc['wilcoxon_stat']:.1f}\np={roc['p_value']:.1e}\nΔ%={roc['win_percent']:.1f}",
            'prc': f"S={prc['wilcoxon_stat']:.1f}\np={prc['p_value']:.1e}\nΔ%={prc['win_percent']:.1f}"
        })

    x_roc_g1 = x_base - 1.5 * bar_width
    x_roc_g2 = x_base - 0.5 * bar_width
    x_prc_g1 = x_base + 0.5 * bar_width
    x_prc_g2 = x_base + 1.5 * bar_width

    ax.bar(x_roc_g1, heights['AUROC-G1'], width=bar_width, label='AUROC Group 1', color='skyblue')
    ax.bar(x_roc_g2, heights['AUROC-G2'], width=bar_width, label='AUROC Group 2', color='dodgerblue')
    ax.bar(x_prc_g1, heights['AUPRC-G1'], width=bar_width, label='AUPRC Group 1', color='salmon')
    ax.bar(x_prc_g2, heights['AUPRC-G2'], width=bar_width, label='AUPRC Group 2', color='firebrick')

    for i in range(len(labels)):
        y_roc = max(heights['AUROC-G1'][i], heights['AUROC-G2'][i])
        y_prc = max(heights['AUPRC-G1'][i], heights['AUPRC-G2'][i])
        # shift annotations a bit horizontally away from bars to avoid overlap
        ax.text(x_base[i] - bar_width*1.2, y_roc + 0.015, annotations[i]['roc'],
                ha='center', va='bottom', fontsize=9)
        ax.text(x_base[i] + bar_width*1.2, y_prc + 0.015, annotations[i]['prc'],
                ha='center', va='bottom', fontsize=9)

    ax.set_xticks(x_base)
    ax.set_xticklabels(labels)
    ax.set_ylabel(f'{stat_to_plot.capitalize()} Value')
    ax.set_title(f'Comparison of AUROC and AUPRC by {stat_to_plot.capitalize()} with Wilcoxon p-values and Win %',
                 fontsize=16, pad=20)
    ax.legend()
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.show()



def main():
    mis_df = pd.read_excel("mismatch_sum.xlsx")
    guide_df =pd.read_excel("summary_by_guide.xlsx")
    
    attribute_set = [checkBalance ,checkFeatures,]
    pVals = []
    for func in attribute_set:
        pVal = func(mis_df, guide_df)
        pVals.append((func.__name__, pVal))
    print(pVals)
    # Plot after computing stats
    plot_results(pVals)
if __name__ == "__main__":
    main()
