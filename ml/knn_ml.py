import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import seaborn as sns
from sklearn.decomposition import PCA
from shared import PLOT_PATH, ROOT_FOLDER, RESULTS_FOLDER, DataLoader
from data import DemoTestDataLoader

import warnings
warnings.filterwarnings("ignore")



class AnalysisCase:

    def __init__(self, analysis_name: str = '',  predictor_name: str = '', feature_list=None):
        self.analysis_name = analysis_name
        self.predictor_name = predictor_name
        self.feature_list = feature_list if feature_list is not None else [self.predictor_name]
        self._disease_name = ''
        self._perm_id = None

    def get_features(self, data):
        if len(self.feature_list) == 1:
            features = data[self.feature_list[0]].values.reshape((-1, 1))
        else:
            features = data[self.feature_list].values
        return features

    @property
    def disease_name(self):
        return self._disease_name

    @disease_name.setter
    def disease_name(self, value):
        self._disease_name = value
        self._perm_id = f'{self.analysis_name}-{self._disease_name}-{self.predictor_name}'

    @property
    def perm_id(self):
        return self._perm_id


class MLAnalysis:

    def __init__(self, analysis_name, data_loader_cls, suffix=None):
        self.analysis_name = analysis_name
        self.data_loader = data_loader_cls() if not isinstance(data_loader_cls, DataLoader) else data_loader_cls
        self.suffix = suffix
        self.result_list = []
        self.project_folder = RESULTS_FOLDER.joinpath('photonai_output')
        self.project_folder.mkdir(parents=True, exist_ok=True)

    def get_hyperpipe(self):
        from sklearn.model_selection import StratifiedKFold
        from photonai import ClassificationPipe, PipelineElement, OutputSettings
        from photonai.optimization import MinimumPerformanceConstraint


        clf_pipe = ClassificationPipe(self.analysis_name,
                                      outer_cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=1337),
                                      inner_cv=StratifiedKFold(n_splits=10, shuffle=True, random_state=1337),
                                      add_default_pipeline_elements=False,
                                      verbosity=-1,
                                      best_config_metric="balanced_accuracy",
                                      performance_constraints=[MinimumPerformanceConstraint('f1_score',
                                                                                             0.35, 'mean'),
                                                               MinimumPerformanceConstraint('balanced_accuracy',
                                                                                            0.4, 'mean')
                                                               ],
                                      project_folder = self.project_folder
                                      )

        clf_pipe += PipelineElement("ImbalancedDataTransformer",
                                    hyperparameters={'method_name': ['RandomUnderSampler',
                                                                     "SMOTE",
                                                                     ]}
                                    )
        clf_pipe += PipelineElement('StandardScaler')
                
        clf_pipe += PipelineElement("SVC",
                                    hyperparameters={'C': [0.5, 1, 5, 10, 100, 500, 1000, 5000],
                                                     'gamma': ['auto', 'scale']
                                    },
                                    class_weight='balanced',
                                    max_iter=int(1e06))
        return clf_pipe

    def prepare(self):

        self.data_loader.load_data(data_spec="knn_data", apply_filter=True)                

        self.plot_path = PLOT_PATH.joinpath(f'ml_plots/{self.analysis_name}')
        self.plot_path.mkdir(parents=True, exist_ok=True)

    def run(self):
        cases = {
            'curve_z_total': AnalysisCase(self.analysis_name, 'curve_z_total'),
            # 'BAG_SVM': AnalysisCase(self.analysis_name, 'BAG_SVM'),
            # 'Z_sum': AnalysisCase(self.analysis_name, predictor_name="Z_sum"),
            # 'Z_num': AnalysisCase(self.analysis_name, predictor_name="Z_num"),
            # 'Z_avg': AnalysisCase(self.analysis_name, predictor_name="Z_avg"),
            # 'Z_umap': AnalysisCase(self.analysis_name, predictor_name="Z_umap"),
        }

        self.prepare()        
        output_records = []
        
        for disease_name, disease in self.data_loader.specifier.disease_dict.items():
            group_data = self.data_loader.get_data_for_controls_and_(disease_name, match=False)

            target = np.zeros((group_data.shape[0]))
            target[group_data[self.data_loader.specifier.diagnosis_encoded] != "HC"] = 1

            for analysis_id, analysis_item in cases.items():

                print(f'{"*" * 35} {disease_name} <- {analysis_item.predictor_name} {"*" * 35}')
                analysis_item.disease_name = disease_name
                features = analysis_item.get_features(group_data)
                not_nan_index = np.squeeze(~np.isnan(features))
                loc_features = np.copy(features[not_nan_index])
                loc_target = np.copy(target[not_nan_index])
            
                self.fit_ml_model(loc_features, loc_target, analysis_item)
                self.save_results()
                    

    def fit_ml_model(self, features, targets, analysis_case):
        print("Fit ML Model...")
        clf_pipe = self.get_hyperpipe()
        clf_pipe.fit(features, targets)

        print(clf_pipe.results.best_config.human_readable_config)
        results = {"disease": analysis_case.disease_name, "predictor_set": analysis_case.predictor_name}
        # add it in a specific order so that it is pretty in csv
        for m in ["recall", "specificity", "precision", "f1_score", "balanced_accuracy"]:
            metric_val = clf_pipe.results.get_test_metric(m)
            metric_std = clf_pipe.results.get_test_metric(m, "std")
            results[m] = metric_val
            results[f"{m}_std"] = metric_std
            print(m, metric_val, metric_std)

        self.result_list.append(results)

    def save_results(self):
        result_df = pd.DataFrame.from_records(self.result_list)
        result_df.sort_values(by=["disease", "balanced_accuracy"], inplace=True)
        fname = f"results/knn_ml_results_{self.analysis_name}.csv" if self.suffix is None else f"results/knn_ml_results_{self.analysis_name}_{self.suffix}.csv"
        result_df.to_csv(ROOT_FOLDER.joinpath(fname))


def join_csvs(suffix = None):
    result_csvs = RESULTS_FOLDER.glob('*.csv')
    results_df = None
    for result_csv in result_csvs:
        name_of_study = result_csv.stem.split('_')[-1]
        loaded_df = pd.read_csv(result_csv)
        loaded_df["study"] = [name_of_study] * loaded_df.shape[0]
        results_df = loaded_df if results_df is None else pd.concat([results_df, loaded_df],
                                                                     ignore_index=True, axis=0)
    if suffix is not None: 
        fname = f'ml_results_joined_{suffix}.csv'
    else:
        fname = 'ml_results_joined.csv'
    results_df.to_csv(RESULTS_FOLDER.parent.joinpath(fname), index=False)


def training(suffix=None):

    RESULTS_FOLDER.mkdir(exist_ok=True, parents=True)

    neuro_dict = {'test': DemoTestDataLoader}

    for name, loader in neuro_dict.items():
       analyser = MLAnalysis(name, loader, suffix=suffix)
       analyser.run()
    join_csvs(suffix)

if __name__ == '__main__':  
    training()   
