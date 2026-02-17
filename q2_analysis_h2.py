import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.formula.api as smf
import os

sns.set_theme(style='whitegrid')

FUNCTION_WORDS = set([
    'the', 'a', 'an', 'and', 'or', 'but', 'if', 'because', 'as', 'what',
    'when', 'where', 'who', 'which', 'this', 'that', 'these', 'those',
    'i', 'you', 'he', 'she', 'it', 'we', 'they', 'me', 'him', 'her', 'us', 'them',
    'my', 'your', 'his', 'its', 'our', 'their', 'mine', 'yours', 'hers', 'ours', 'theirs',
    'in', 'on', 'at', 'by', 'for', 'with', 'about', 'against', 'between', 'into', 'through',
    'during', 'before', 'after', 'above', 'below', 'to', 'from', 'up', 'down', 'out', 'off',
    'over', 'under', 'again', 'further', 'then', 'once', 'here', 'there', 'why', 'how',
    'all', 'any', 'both', 'each', 'few', 'more', 'most', 'other', 'some', 'such',
    'no', 'nor', 'not', 'only', 'own', 'same', 'so', 'than', 'too', 'very',
    'can', 'will', 'just', 'should', 'now', 'are', 'is', 'was', 'were', 'have', 'has', 'had'
])

def classify_word(word):
    if str(word).lower() in FUNCTION_WORDS:
        return 'Function'
    return 'Content'

def analyze_hypothesis_2():
    print("Loading data...")
    try:
        rt_df = pd.read_csv('./dataset/processed_RTs.tsv', sep='\t')
        mean_rt = rt_df.groupby(['item', 'zone', 'word'])['RT'].mean().reset_index()
        mean_rt.rename(columns={'RT': 'MeanRT'}, inplace=True)
        mean_rt['word_clean'] = mean_rt['word'].astype(str).str.lower().str.strip()

        gpt_path = './dataset/gpt3_probs.tsv'
        gpt_df = pd.read_csv(gpt_path, sep='\t')
        gpt_df.columns = gpt_df.columns.str.strip()
        gpt_df.rename(columns={'prob': 'gpt3_prob', 'probability': 'gpt3_prob'}, inplace=True)

        freq_path = './dataset/freqs/freqs-1.tsv'
        freq_df = pd.read_csv(freq_path, sep='\t', header=None, names=['c','o','word','count','ctx'])
        freq_df['word_clean'] = freq_df['word'].astype(str).str.lower().str.strip()
        freq_sum = freq_df.groupby('word_clean')['count'].sum().reset_index()
        freq_sum['wordfreq'] = freq_sum['count'] / freq_sum['count'].sum()

    except Exception as e:
        print(f"Error loading files: {e}")
        return

    m1 = pd.merge(mean_rt, gpt_df[['item', 'zone', 'gpt3_prob']], on=['item', 'zone'], how='inner')
    data = pd.merge(m1, freq_sum[['word_clean', 'wordfreq']], on='word_clean', how='inner')
    
    data['wordlength'] = data['word_clean'].apply(len)
    data['surprisal'] = -np.log(data['gpt3_prob'] + 1e-9)
    data['word_type'] = data['word_clean'].apply(classify_word)
    
    df_content = data[data['word_type'] == 'Content'].dropna()
    df_function = data[data['word_type'] == 'Function'].dropna()
    
    print(f"Data Split: {len(df_content)} Content words, {len(df_function)} Function words.")
    
    # Model 1: Freq + Length (content)
    m1_res = smf.ols('MeanRT ~ wordfreq + wordlength', data=df_content).fit()
    # Model 2: Surprisal + Length (content)
    m2_res = smf.ols('MeanRT ~ surprisal + wordlength', data=df_content).fit()
    # Model 3: Freq + Length (function)
    m3_res = smf.ols('MeanRT ~ wordfreq + wordlength', data=df_function).fit()
    # Model 4: Surprisal + Length (function)
    m4_res = smf.ols('MeanRT ~ surprisal + wordlength', data=df_function).fit()

    results = pd.DataFrame({
        'Dataset': ['Content', 'Content', 'Function', 'Function'],
        'Model': ['M1 (Freq)', 'M2 (Surprisal)', 'M3 (Freq)', 'M4 (Surprisal)'],
        'R-Squared': [m1_res.rsquared, m2_res.rsquared, m3_res.rsquared, m4_res.rsquared],
        'AIC': [m1_res.aic, m2_res.aic, m3_res.aic, m4_res.aic]
    })
    
    print("\n" + "="*60)
    print("HYPOTHESIS 2 RESULTS")
    print("="*60)
    print(results.to_string(index=False))
    print("="*60)

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle('Hypothesis 2: Content vs. Function Processing', fontsize=16)

    sns.regplot(data=df_content, x='wordfreq', y='MeanRT', ax=axes[0,0], 
                scatter_kws={'alpha':0.1}, line_kws={'color':'red'})
    axes[0,0].set_title(f'Content: Freq vs RT ($R^2={m1_res.rsquared:.3f}$)')
    
    sns.regplot(data=df_content, x='surprisal', y='MeanRT', ax=axes[0,1], 
                scatter_kws={'alpha':0.1, 'color':'orange'}, line_kws={'color':'red'})
    axes[0,1].set_title(f'Content: Surprisal vs RT ($R^2={m2_res.rsquared:.3f}$)')

    sns.regplot(data=df_function, x='wordfreq', y='MeanRT', ax=axes[1,0], 
                scatter_kws={'alpha':0.1, 'color':'green'}, line_kws={'color':'red'})
    axes[1,0].set_title(f'Function: Freq vs RT ($R^2={m3_res.rsquared:.3f}$)')

    sns.regplot(data=df_function, x='surprisal', y='MeanRT', ax=axes[1,1], 
                scatter_kws={'alpha':0.1, 'color':'teal'}, line_kws={'color':'red'})
    axes[1,1].set_title(f'Function: Surprisal vs RT ($R^2={m4_res.rsquared:.3f}$)')

    plt.tight_layout()
    plt.savefig('hypothesis2_comparison.png')
    plt.show()

if __name__ == "__main__":
    analyze_hypothesis_2()