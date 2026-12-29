import pickle
import pandas as pd
import numpy as np
import os

OUT_DIR = r'D:\ML_PROJECT\data\processed'
meta_geo = pd.read_csv(os.path.join(OUT_DIR, 'cv_metadata.csv'), index_col=0)

print('=== TRAINING DATA CLASS DISTRIBUTION ===')
print(meta_geo['label'].value_counts().sort_index())
print(f'\nTotal: {len(meta_geo)}')
print(f'iCCA (0): {sum(meta_geo["label"]==0)}')
print(f'PDAC (1): {sum(meta_geo["label"]==1)}')
print(f'Normal (-1): {sum(meta_geo["label"]==-1)}')

print('\n=== BY COHORT ===')
for cohort in meta_geo['cohort'].unique():
    cohort_data = meta_geo[meta_geo['cohort'] == cohort]
    icca = sum(cohort_data['label'] == 0)
    pdac = sum(cohort_data['label'] == 1)
    normal = sum(cohort_data['label'] == -1)
    print(f'{cohort}: iCCA={icca}, PDAC={pdac}, Normal={normal}')

print('\n=== KEY INSIGHT: CV SPLITS ===')
with open(os.path.join(OUT_DIR, 'cv_splits.pkl'), 'rb') as f:
    cv_splits = pickle.load(f)

for fold_key in sorted(cv_splits.keys()):
    fold = cv_splits[fold_key]
    test_cohorts = fold['test_cohorts']
    print(f"Fold {fold['fold_id']}: Test cohorts = {test_cohorts}")
