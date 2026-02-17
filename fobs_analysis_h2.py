import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import ttest_rel

def balanced_affix_test():
    df = pd.read_csv('fobs_lexicon.csv')
    all_words = set(df['word_clean'].unique())
    
    suffixes = ['er', 'ly', 'ment']
    data = []

    for _, row in df.iterrows():
        word = str(row['word_clean'])
        
        for s in suffixes:
            if word.endswith(s) and len(word) > len(s) + 2:
                stem = word[:-len(s)]
                is_real = False
                
                if stem in all_words:
                    is_real = True
                elif (stem + 'e') in all_words:
                    is_real = True
                
                label = 'Real' if is_real else 'Pseudo'
                data.append({
                    'word': word, 
                    'type': label, 
                    'suffix': s, 
                    'rt': row['mean_RT'], 
                    'freq': row['prob'], 
                    'len': len(word)
                })
                break

    full_affix_df = pd.DataFrame(data)
    real_df = full_affix_df[full_affix_df['type'] == 'Real'].sort_values('freq', ascending=False)
    pseudo_df = full_affix_df[full_affix_df['type'] == 'Pseudo'].copy()
    
    final_pairs = []
    used_pseudo = set()

    for _, r_row in real_df.iterrows():
        candidates = pseudo_df[
            (pseudo_df['len'] == r_row['len']) & 
            (~pseudo_df['word'].isin(used_pseudo))
        ]
        
        if not candidates.empty:
            candidates = candidates.assign(f_diff=abs(candidates['freq'] - r_row['freq']))
            best_p = candidates.sort_values('f_diff').iloc[0]
            final_pairs.append(r_row)
            final_pairs.append(best_p)
            used_pseudo.add(best_p['word'])

    balanced_df = pd.DataFrame(final_pairs)

    print("\n" + "="*60)
    print(f"{'BALANCED MORPHOLOGICAL ANALYSIS (N=' + str(len(balanced_df)//2) + ' pairs)':^60}")
    print("="*60)
    
    summary = balanced_df.groupby('type')['rt'].agg(['mean', 'std', 'count'])
    print(summary)

    r_rts = balanced_df[balanced_df['type'] == 'Real']['rt']
    p_rts = balanced_df[balanced_df['type'] == 'Pseudo']['rt']
    t_stat, p_val = ttest_rel(p_rts, r_rts)
    
    print("-" * 60)
    print(f"Mean Difference (Pseudo - Real): {p_rts.mean() - r_rts.mean():.2f} ms")
    print(f"Paired t-test: t = {t_stat:.4f}, p = {p_val:.4f}")

    plt.figure(figsize=(8, 6))
    sns.barplot(data=balanced_df, x='type', y='rt', hue='type', palette='Set1', capsize=.1, legend=False)
    sns.stripplot(data=balanced_df, x='type', y='rt', color='black', alpha=0.3)
    plt.title('Processing Time: Pseudo vs Real (Balanced Groups)')
    plt.savefig('balanced_affix_comparison.png')
    plt.show()

if __name__ == "__main__":
    balanced_affix_test()