import pandas as pd
import nltk
from nltk.stem import WordNetLemmatizer
from scipy.stats import pearsonr
import os

nltk.download('wordnet')
lemmatizer = WordNetLemmatizer()

def create_fobs_lexicon():
    if not os.path.exists('mean_RT_per_word.csv'):
        print("Error: 'mean_RT_per_word.csv' not found.")
        return
    
    df = pd.read_csv('mean_RT_per_word.csv')
    df['word_clean'] = df['word'].astype(str).str.lower().str.strip()
    lexicon_rt = df.groupby('word_clean')['mean_RT'].mean().reset_index()

    freq_path = './dataset/freqs/freqs-1.tsv'
    freq_df = pd.read_csv(freq_path, sep='\t', header=None, 
                          names=['code', 'order', 'word', 'count', 'context'])
    
    freq_df['word_clean'] = freq_df['word'].astype(str).str.lower().str.strip()
    total_count = freq_df['count'].sum()
    freq_df['prob'] = freq_df['count'] / total_count
    
    freq_unique = freq_df[['word_clean', 'prob']].drop_duplicates('word_clean')
    fobs_base = pd.merge(lexicon_rt, freq_unique, on='word_clean', how='inner')
    fobs_base['root'] = fobs_base['word_clean'].apply(lambda x: lemmatizer.lemmatize(x))

    bin_totals = fobs_base.groupby('root')['prob'].sum().reset_index()
    bin_totals.rename(columns={'prob': 'root_prob'}, inplace=True)
    
    fobs_model = pd.merge(fobs_base, bin_totals, on='root')
    fobs_model = fobs_model.sort_values(by=['root_prob', 'prob'], ascending=False)
    fobs_model['bin_rank'] = fobs_model.groupby('root')['prob'].rank(ascending=False, method='first')

    fobs_model = fobs_model[['root', 'word_clean', 'root_prob', 'prob', 'bin_rank', 'mean_RT']]
    fobs_model.to_csv('fobs_lexicon_final.csv', index=False)

if __name__ == "__main__":
    create_fobs_lexicon()