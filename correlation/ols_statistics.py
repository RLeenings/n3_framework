import os
import json
import multiprocessing
import pandas as pd
import numpy as np
import logging
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Union

from statsmodels.stats.multitest import multipletests
from sklearn.preprocessing import LabelEncoder
from correlation.ols_model import OLSModel
from shared import DataLoader


class OLSStatistics:

    def __init__(self,
                 name: str,
                 data_loader: DataLoader,
                 target_variable: str,
                 target_categorical: bool = False,
                 columns_to_iterate: list = None,
                 plot: bool = True,
                 output_dir: Union[str, Path] = '',
                 n_processes: int = 1,
                 exploratory_mode: int = False,
                 calculate_ci: bool = False,
                 columns_to_iterate_categorical: list[bool] = None,
                 **kwargs):

        self.name = name
        self.target_variable = target_variable
        self.target_categorical = target_categorical
        self.n_processes = n_processes
        self.kwargs_for_ols = kwargs
        self.calculate_ci = calculate_ci

        # if using it in another project: refactor
        self.data = data_loader.data
        self.exploratory_mode = exploratory_mode
        self.columns_to_iterate = columns_to_iterate if columns_to_iterate is not None else list(self.data.columns)
        self.columns_to_iterate_categorical = columns_to_iterate_categorical
        if not self.exploratory_mode and self.columns_to_iterate_categorical is None:
            logging.debug("No Predictor->Categorical association found. Assuming no categorical values")
            self.columns_to_iterate_categorical = [False] * len(self.columns_to_iterate)

        self.age_column = data_loader.specifier.age_encoded
        self.sex_column = data_loader.specifier.sex_encoded
        self.site_column = data_loader.specifier.site
        self.diagnosis_column = data_loader.specifier.diagnosis_encoded

        self.column_selector = [self.target_variable,
                                self.age_column,
                                self.age_column + "_squared",
                                self.sex_column,
                                self.site_column]

        self.covariates = {'age': self.age_column,
                           # 'age_squared': self.age_column + '_squared',
                           'gender': f'C({self.sex_column}, Sum)'}
        if self.site_column:
            self.covariates['site'] = f'C({self.site_column}, Sum)'

        # --------------------------------------

        self.plot = plot
        self.output_directory = Path(output_dir) if not isinstance(output_dir, Path) else output_dir
        self.output_directory = self.output_directory.joinpath(self.name)
        self.output_directory = self.output_directory.joinpath(self.target_variable)
        self.output_directory.joinpath('plots').mkdir(parents=True, exist_ok=True)
        self.output_directory_json = self.output_directory.joinpath('json')
        self.output_directory_json.mkdir(exist_ok=True)

    @staticmethod
    def remove_common_data_issues(data_to_clean: pd.Series):
        def clean_value(x):
            if isinstance(x, str):
                x = x.replace('>', '')
                x = x.replace('<', '')
                x = x.replace('-', '')
                x = x.replace('NaN', '')
                x = x.replace(' ', '')
            return x

        data_to_clean = data_to_clean.apply(clean_value)
        data_to_clean = data_to_clean.apply(pd.to_numeric, errors='ignore')
        return data_to_clean

    def prepare_variable(self, anova_data, variable_name):
        # remove nans
        na_values = (anova_data[variable_name] == -99) | (anova_data[variable_name] == np.nan)
        anova_data = anova_data[~na_values]
        anova_data = anova_data.dropna(subset=[variable_name])

        if anova_data.shape[0] == 0:
            return None, None

        categorical_estimate = False

        # encode strings
        if anova_data[variable_name].dtype.char == 'O':
            logging.info("Got a string variable, cleaning and converting ", variable_name)
            # anova_data[variable_name] = self.remove_common_data_issues(anova_data[variable_name])

            # if its still a string:
            if anova_data[variable_name].apply(lambda x: isinstance(x, str)).all():
                anova_data[variable_name] = LabelEncoder().fit_transform(anova_data[variable_name])
                categorical_estimate = True
            else:
                try:
                    anova_data[variable_name] = anova_data[variable_name].astype(float)
                except Exception as e:
                    logging.error(e)
                    logging.error("Falling back to label encoding.")
                    anova_data[variable_name] = LabelEncoder().fit_transform(anova_data[variable_name])
                    categorical_estimate = True

        if anova_data[variable_name].nunique() < 10:
            categorical_estimate = True

        # too few people
        if anova_data.shape[0] < 35:
            logging.debug("Not enough samples for ", variable_name)
            return None, None

        # only one target class
        if len(anova_data[variable_name].unique()) == 1:
            logging.debug("Only one target class after cleaning for ", variable_name)
            return None, None

        return anova_data, categorical_estimate
      
    @staticmethod
    def run_model(model):
        model.run()
        print(os.getpid(), " Finished ", model.predictor, flush=True)

    def run(self):

        if self.n_processes > 1:
            model_list = list()

        for var_idx, outcome_variable in enumerate(self.columns_to_iterate):

            continue_ = True
            if self.exploratory_mode:
                continue_ = not outcome_variable == self.target_variable

            if continue_:
                relevant_columns = list(self.column_selector)
                if outcome_variable not in relevant_columns:
                    relevant_columns.append(outcome_variable)                

                anova_data = self.data[relevant_columns].copy()

                if self.exploratory_mode:
                    anova_data, estimate_if_categorical = self.prepare_variable(anova_data, outcome_variable)
                else:
                    estimate_if_categorical = self.columns_to_iterate_categorical[var_idx]
                    if estimate_if_categorical:
                        anova_data[outcome_variable] = anova_data[outcome_variable].astype('category').cat.codes

                if anova_data is not None:

                    if self.plot:
                        plt.figure()
                        plt.hist(anova_data[outcome_variable])
                        plt.title(str(outcome_variable))
                        plt.savefig(self.output_directory.joinpath(f'plots/{outcome_variable}.png'))
                        plt.close()


                    statistic_model = OLSModel(sample=anova_data,
                                               target_variable=outcome_variable,
                                               target_categorical=estimate_if_categorical,
                                               predictor_variable=self.target_variable,
                                               predictor_categorical=self.target_categorical,
                                               covariates=self.covariates,
                                               output_directory=self.output_directory_json,
                                               calculate_ci=self.calculate_ci,
                                               verbose=True if self.n_processes == 1 else False,
                                               **self.kwargs_for_ols)
                    if self.n_processes > 1:
                        logging.debug("Queueing ", outcome_variable)
                        model_list.append(statistic_model)
                    else:
                        statistic_model.run()

        if self.n_processes > 1 and len(model_list) > 0:
            with multiprocessing.Pool(processes=self.n_processes) as pool:
                pool.map(self.run_model, model_list)
                pool.close()
                pool.join()

    def correct_p(self):
        result_df = self.load_results()
        if not result_df.empty:
            # correct p values
            reject, pvals_corrected, _, _ = multipletests(pvals=result_df["p_uncorrected"],
                                                          alpha=0.05,
                                                          method='fdr_by')
            logging.info("\n{} of {} tests are significant after correction".format(np.sum(reject), len(reject)))
            result_df["p_corrected"] = pvals_corrected
            result_df["h0_rejected"] = reject
            self.save_results(result_df)
        return result_df

    def load_results(self):
        result_records = [json.load(open(file, 'r')) for file in self.output_directory_json.glob('*.json')]
        result_df = pd.DataFrame.from_records(result_records)
        return result_df

    def save_results(self, result_df):
        sort_key1 = next((sk for sk in ["p_corrected", "p_uncorrected"] if sk in result_df), None)
        if sort_key1:
            result_df.sort_values(by=["categorical", sort_key1], inplace=True)
        result_df.to_csv(self.output_directory.joinpath(f"statistics_{self.name}_{self.target_variable}.csv"), index=False)
        return result_df





