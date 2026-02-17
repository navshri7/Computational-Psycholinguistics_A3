import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.formula.api as smf
import os

sns.set_theme(style='whitegrid')

def compare_models():
    try:
        rt_df = pd.read_csv('./dataset/processed_RTs.tsv', sep='\t')
        
        mean_rt = rt_df.groupby(['item', 'zone', 'word'])['RT'].mean().reset_index()
        mean_rt.rename(columns={'RT': 'MeanRTperword'}, inplace=True)
        mean_rt['word_clean'] = mean_rt['word'].astype(str).str.lower().str.strip()
        
    except FileNotFoundError:
        print("Error: 'processed_RTs.tsv' not found.")
        return

    try:
        freq_path = os.path.join('./dataset/freqs', 'freqs-1.tsv')
        freq_df = pd.read_csv(freq_path, sep='\t', header=None, 
                              names=['code', 'order', 'word', 'count', 'context'])

        freq_df['word_clean'] = freq_df['word'].astype(str).str.lower().str.strip()
        freq_summed = freq_df.groupby('word_clean')['count'].sum().reset_index()
        total_tokens = freq_summed['count'].sum()
        freq_summed['wordfreq'] = freq_summed['count'] / total_tokens
        
    except FileNotFoundError:
        print("Error: 'freqs-1.tsv' not found.")
        return

    gpt_filename = 'gpt3_probs.tsv' 
    gpt_path = os.path.join('./dataset', gpt_filename)
    
    print(f"Loading {gpt_path}...")
    try:
        gpt_df = pd.read_csv(gpt_path, sep='\t')
        gpt_df.columns = gpt_df.columns.str.strip()
        
        if 'prob' in gpt_df.columns:
            gpt_df.rename(columns={'prob': 'gpt3_prob'}, inplace=True)
        elif 'probability' in gpt_df.columns:
             gpt_df.rename(columns={'probability': 'gpt3_prob'}, inplace=True)
        else:
            print(f"Error: Could not find 'prob' column. Found: {gpt_df.columns.tolist()}")
            return

    except FileNotFoundError:
        print(f"Error: '{gpt_path}' not found.")
        return
    except Exception as e:
        print(f"Error reading GPT file: {e}")
        return

    print("Merging data...")
    merged_step1 = pd.merge(mean_rt, gpt_df[['item', 'zone', 'gpt3_prob']], 
                            on=['item', 'zone'], how='inner')
    final_df = pd.merge(merged_step1, freq_summed[['word_clean', 'wordfreq']], 
                        on='word_clean', how='inner')

    final_df['wordlength'] = final_df['word_clean'].apply(len)
    final_df['surprisal'] = -np.log(final_df['gpt3_prob'] + 1e-9)
    final_df = final_df.dropna(subset=['MeanRTperword', 'wordfreq', 'surprisal', 'wordlength'])
    
    print(f"N = {len(final_df)} word instances.")

    print("\nFitting Model 1: MeanRT ~ wordfreq + wordlength")
    model1 = smf.ols('MeanRTperword ~ wordfreq + wordlength', data=final_df).fit()
    
    print("Fitting Model 2: MeanRT ~ surprisal + wordlength")
    model2 = smf.ols('MeanRTperword ~ surprisal + wordlength', data=final_df).fit()

    print("\n" + "="*66)
    print("MODEL COMPARISON RESULTS")
    print("="*66)
    print(f"{'Metric':<20} | {'Model 1 (Freq)':<20} | {'Model 2 (GPT-3)':<20}")
    print("-" * 66)
    print(f"{'R-squared':<20} | {model1.rsquared:<20.4f} | {model2.rsquared:<20.4f}")
    print(f"{'AIC':<20} | {model1.aic:<20.1f} | {model2.aic:<20.1f}")
    print("-" * 66)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    sns.regplot(data=final_df, x='wordfreq', y='MeanRTperword', ax=axes[0],
                scatter_kws={'alpha':0.1, 'color':'gray'}, line_kws={'color':'red'})
    axes[0].set_title(f'Model 1: Freq vs RT\n$R^2 = {model1.rsquared:.3f}$')
    axes[0].set_xlabel('Word Frequency (Unigram Prob)')
    axes[0].set_ylabel('Mean Reading Time (ms)')

    sns.regplot(data=final_df, x='surprisal', y='MeanRTperword', ax=axes[1],
                scatter_kws={'alpha':0.1, 'color':'teal'}, line_kws={'color':'red'})
    axes[1].set_title(f'Model 2: Surprisal vs RT\n$R^2 = {model2.rsquared:.3f}$')
    axes[1].set_xlabel('GPT-3 Surprisal [-log(prob)]')
    axes[1].set_ylabel('Mean Reading Time (ms)')

    plt.tight_layout()
    plt.savefig('model_comparison_plots.png')
    plt.show()

if __name__ == "__main__":
    compare_models()