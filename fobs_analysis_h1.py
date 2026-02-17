import pandas as pd
import numpy as np
import statsmodels.formula.api as smf

df = pd.read_csv('fobs_lexicon.csv')

df['word_len'] = df['word_clean'].apply(len)
df['root_len'] = df['root'].apply(len)

df['log_word_freq'] = np.log(df['prob'] + 1e-10)
df['log_root_freq'] = np.log(df['root_prob'] + 1e-10)

# --- Model 1: Surface Level ---
model1 = smf.ols('mean_RT ~ log_word_freq + word_len', data=df).fit()

# --- Model 2: Lemma Level ---
model2 = smf.ols('mean_RT ~ log_root_freq + root_len', data=df).fit()

print("MODEL 1 (Surface) R-squared:", model1.rsquared)
print("MODEL 2 (Lemma) R-squared:  ", model2.rsquared)
print("\n--- Model 1 Coefficients ---")
print(model1.params)
print("\n--- Model 2 Coefficients ---")
print(model2.params)