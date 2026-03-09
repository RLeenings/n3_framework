import pandas as pd
import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import StratifiedShuffleSplit
from shared import BRAIN_MEASURES
from pathlib import Path


output_path = Path('./data')

N = 50000
min_age, max_age = 20, 70

age = np.random.randint(min_age, max_age+1, size=(N,))
sex = np.random.randint(0, 1, size=(N,))

hc_weight = 0.75
class_weights = np.array([hc_weight, 0.10, 0.075, 0.075])

features, labels = make_classification(n_samples=N, 
                           n_features=len(BRAIN_MEASURES), n_informative=len(BRAIN_MEASURES) - 1, n_redundant=0, 
                           n_classes=4, n_clusters_per_class=3, weights=class_weights,
                           random_state=137)

# for l in np.unique(labels):
#     print(l, np.sum(labels==l))

assign_to_train = 0.5

shuffler = StratifiedShuffleSplit(n_splits=1, test_size=1-assign_to_train)


train_df, test_df = pd.DataFrame(), pd.DataFrame()    
for case, info in {'age': {'features': age, 'columns': ['age']},
             'sex' : {'features': sex, 'columns': ['sex']},
             'data': {'features': features, 'labels': labels, 'columns': BRAIN_MEASURES} 
            }.items():
    
    f = info['features']
    l = info['features'] if 'labels' not in info else info['labels']
    
    if case != "data":
        train_idx, test_idx = next(iter(shuffler.split(f, l)))    
    else:
        train_base = np.where(l == 0)[0]        
        train_idx = np.random.choice(train_base, train_df.shape[0], replace=False)
        test_idx = [i for i in np.arange(N) if i not in train_idx] 
 
    train_df = pd.concat((train_df, pd.DataFrame(f[train_idx] , 
                                                 columns=info['columns'])), axis=1)
    test_df = pd.concat((test_df, pd.DataFrame(f[test_idx] , 
                                               columns=info['columns'])), axis=1)
    
    if case == "data":
        train_df = pd.concat((train_df, pd.DataFrame(l[train_idx] , 
                                                        columns=['label'])), axis=1)
        test_df = pd.concat((test_df, pd.DataFrame(l[test_idx] , 
                                                    columns=['label'])), axis=1)


train_df['site'] = 1
test_df['site'] = 1

train_df.to_csv(output_path / 'train' / 'normative_data.csv', index=False)
test_df.to_csv(output_path / 'test' / 'disease_data.csv', index=False)