import pickle
import pandas as pd

with open('data/processed/cv_splits.pkl', 'rb') as f:
    splits = pickle.load(f)

meta = pd.read_csv('data/processed/cv_metadata.csv', index_col=0)

for fold_key in sorted(splits.keys()):
    fold = splits[fold_key]
    test_meta = meta.loc[fold['test_idx']]
    print(f"\nFold {fold['fold_id']}:")
    print(f"  Test samples: {len(fold['test_idx'])}")
    print(f"  Test cohorts: {fold['test_cohorts']}")
    print(f"  Actual test cohorts in data: {test_meta['cohort'].unique().tolist()}")
    print(f"  Test sample breakdown: {test_meta.groupby('cohort')['label'].value_counts().to_dict()}")
