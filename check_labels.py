import pickle
import pandas as pd

with open('data/processed/cv_splits.pkl', 'rb') as f:
    splits = pickle.load(f)

meta = pd.read_csv('data/processed/cv_metadata.csv', index_col=0)

for fold_id in [1, 2, 3]:
    fold = splits[f'fold_{fold_id}']
    train_meta = meta.loc[fold['train_idx']]
    test_meta = meta.loc[fold['test_idx']]
    print(f'\nFold {fold_id}:')
    print(f'  Training labels: {sorted(train_meta["label"].unique())}')
    print(f'  Test labels: {sorted(test_meta["label"].unique())}')
    print(f'  Training roles: {train_meta["role"].unique().tolist()}')
    print(f'  Test roles: {test_meta["role"].unique().tolist()}')
