import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr
import os

sns.set_theme(style='whitegrid')

def analyze_natural_stories():
    try:
        rt_df = pd.read_csv('./dataset/processed_RTs.tsv', sep='\t')
        mean_rt_df = rt_df.groupby(['item', 'zone', 'word'])['RT'].mean().reset_index()
        mean_rt_df.rename(columns={'RT': 'mean_RT'}, inplace=True)        
        mean_rt_df.to_csv('./mean_RT_per_word.csv', index=False)

        mean_rt_df['word_clean'] = mean_rt_df['word'].astype(str).str.lower().str.strip()

    except FileNotFoundError:
        print("Error: './dataset/processed_RTs.tsv' not found.")
        return

    freq_path = os.path.join('./dataset/freqs', 'freqs-1.tsv')
    
    try:
        freq_df = pd.read_csv(freq_path, sep='\t', header=None, 
                              names=['token_code', 'ngram_order', 'word', 'count_ngram', 'count_context'])
        freq_df['word_clean'] = freq_df['word'].astype(str).str.lower().str.strip()
        freq_summed = freq_df.groupby('word_clean')['count_ngram'].sum().reset_index()
        
        total_corpus_count = freq_summed['count_ngram'].sum()
        freq_summed['frequency_prob'] = freq_summed['count_ngram'] / total_corpus_count
        
    except FileNotFoundError:
        print(f"Error: {freq_path} not found.")
        return

    merged_df = pd.merge(mean_rt_df, freq_summed, on='word_clean', how='left')
    merged_df['length'] = merged_df['word_clean'].apply(len)
    final_df = merged_df.dropna(subset=['frequency_prob', 'mean_RT']).copy()
    print(f"Merge Complete: {len(final_df)} words retained for correlation analysis.")

    plt.figure(figsize=(10, 6))
    sns.lineplot(data=final_df, x='length', y='mean_RT', marker='o', color='b', errorbar=None)
    plt.title('Task 2: Word Length vs. Mean RT')
    plt.xlabel('Word Length (characters)')
    plt.ylabel('Mean RT (ms)')
    plt.savefig('task2_length_rt.png')
    plt.show()

    plt.figure(figsize=(10, 6))
    sns.scatterplot(data=final_df, x='frequency_prob', y='mean_RT', alpha=0.3, edgecolor=None, color='teal')
    plt.xscale('log')
    plt.title('Task 3: Word Frequency vs. Mean RT (Log Scale)')
    plt.xlabel('Word Frequency (MLE Probability)')
    plt.ylabel('Mean RT (ms)')
    plt.savefig('task3_freq_rt.png')
    plt.show()
    
    r_len_freq, _ = pearsonr(final_df['length'], final_df['frequency_prob'])
    r_len_rt, _   = pearsonr(final_df['length'], final_df['mean_RT'])
    r_freq_rt, _  = pearsonr(final_df['frequency_prob'], final_df['mean_RT'])

    print("\n" + "="*45)
    print(f"{'CORRELATION RESULTS':^45}")
    print("="*45)
    print(f"(4) Pearson r (Length & Frequency):  {r_len_freq:8.4f}")
    print(f"(5) Pearson r (Length & Mean RT):    {r_len_rt:8.4f}")
    print(f"(6) Pearson r (Frequency & Mean RT): {r_freq_rt:8.4f}")
    print("="*45)

if __name__ == "__main__":
    analyze_natural_stories()