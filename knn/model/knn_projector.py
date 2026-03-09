import tqdm
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import BaseEstimator
from sklearn.preprocessing import StandardScaler
from shared import DataLoader, BRAIN_MEASURES, KNN_MODEL_FOLDER
from knn import OutlierKNN, OutlierCurveKNN
from pathlib import Path

import matplotlib
# matplotlib.use('TkAgg')


class KNNProjection(BaseEstimator):
    z_score_column = "z_score"
    density_column = "density_score"


    def __init__(self,
                 model_path: Path = None,
                 data_loader: DataLoader = None,
                 load_knn_train_data: bool = False,
                 norm_group: str = 'gender',
                 num_neighbors: int = None):

        assert norm_group in ["age", "gender"]
        self.data_loader = data_loader
        self.load_knn_train_data = load_knn_train_data
        self.norm_group = norm_group
        self.model_path = model_path if model_path else KNN_MODEL_FOLDER
        if not self.model_path.is_dir():
            self.model_path.mkdir(parents=True, exist_ok=True)

        self.num_neighbors = num_neighbors
        self.noise_thresh = {}

        self.train_mode = False
        self.plot = False

        # for photonai
        self.needs_covariates = True
        # self.needs_y = True

    def prepare_data_loader(self, X=None, kwarg_dict=None):
        if self.load_knn_train_data:
            self.data_loader = DataLoader.load_knn_train_data()
            self.data_loader.load_data(data_spec="raw_data", apply_filter=True)
            # print(self.data_loader.data[self.data_loader.specifier.age_encoded].describe())
            # print(np.sum(self.data_loader.data[self.data_loader.specifier.sex_encoded]-1))            
        elif self.data_loader is None:
            new_df = OutlierKNN.dataframe_data(X, kwarg_dict)
            self.data_loader = DataLoader.create(new_df, "knn_train_sklearn")

    def fit(self, X=None, y=None, **kwargs):

        assert("age" in kwargs)
        assert("sex" in kwargs)

        self.prepare_data_loader(X, kwargs)
        self.train_models()
        return self

    def transform(self, X=None, y=None, **kwargs):
        assert "age" in kwargs
        assert "sex" in kwargs
        self.data_loader = DataLoader.create(OutlierKNN.dataframe_data(X, kwargs), "knn_sklearn_project")
        self.project()
        z_scores = self.data_loader.data[self.z_score_column].values.reshape((-1, 1)).astype(float)
        best_age_z_score = self.data_loader.data[self.age_fit_z_score].values.reshape((-1, 1)).astype(float)
        shift_column = self.data_loader.data[self.age_specific_shift_column].values.reshape((-1, 1)).astype(float)
        X = np.concatenate((X, z_scores, best_age_z_score, shift_column), axis=1)
        # new_y = self.data_loader.data[self.best_age_fit_column].values.astype(int)
        # new_y = y
        return X, kwargs

    def project(self):
        self.calculate_z()
        self.calculate_shift()

    def train(self):
        self.train_mode = True
        self.run()

    def run(self):

        self.plot = True
        self.prepare_data_loader()

        if self.train_mode:
            self.train_models()

        self.data_loader.load_data(data_spec="raw_data")
        self.calculate_z()
        self.data_loader.overwrite_csv("knn_data")

        self.data_loader.load_data(data_spec="knn_data")
        self.norm_curves()
        self.data_loader.overwrite_csv("knn_data")

    def train_models(self):
        
        reasonable_size = 75
        max_bin_size = 1500 

        train_info_records = []
        self.data_loader.add_zero_columns(["density"])

        if not self.train_mode:
            pb = tqdm.tqdm(desc="Training KNN", total=(len(self.data_loader.age_range) * len(self.data_loader.genders)) + 2)
        for gender in self.data_loader.gender_iterator():

            gender_data = self.data_loader.get_gender_data(gender)
            if self.train_mode:
                print(f'{gender}: n={gender_data.shape[0]}')

            # all_normalized_density_values = []

            for current_age in self.data_loader.age_iterator():
                train_index = self.data_loader.get_age_gender_index_for_train(current_age, gender)
                age_data = self.data_loader.data[train_index]
                number_of_age_samples = age_data.shape[0]

                if number_of_age_samples > reasonable_size:
                    if self.train_mode:
                        print(f"training {number_of_age_samples:04d} items of "
                              f"age {current_age} with gender {gender} | train_knn")

                    if number_of_age_samples > max_bin_size:
                        permut_selector = np.random.permutation(np.arange(0, number_of_age_samples))
                        age_data = age_data.iloc[permut_selector[:max_bin_size]]


                    bag_obj = OutlierKNN(current_age, gender, self.model_path, num_neighbors=self.num_neighbors)
                    dens_values = bag_obj.norm_neighborhood(age_data[BRAIN_MEASURES], plot=self.plot)
                    train_info_records.append(bag_obj.metadata)
                    bag_obj.save()
             
                    self.data_loader.data.loc[train_index, "density"] = dens_values
            
                    if not self.train_mode:
                        pb.update(1)

            if self.train_mode:
                metadata_df = pd.DataFrame.from_records(train_info_records)
                metadata_df.to_csv(self.data_loader.specifier.plot_folder.joinpath('metadata.csv'))

        # todo: update to only one z-scorer for both genders
        both_gender_indices = (self.data_loader.get_gender_index(1) | self.data_loader.get_gender_index(2))
        is_in_age_range = (self.data_loader.data[self.data_loader.specifier.age_encoded] > self.data_loader.lowest_valid_age)
        both_gender_indices = both_gender_indices & is_in_age_range
        for gender in self.data_loader.gender_iterator():
            gender_obj = OutlierKNN(0, gender, self.model_path)
            gender_index = both_gender_indices
            gender_density = self.data_loader.data.loc[gender_index, "density"].values
            gender_z_scores = gender_obj.z_scores(gender_density, fit=True)
            self.noise_thresh[gender] = np.percentile(np.abs(gender_z_scores), 10)
            # print(self.noise_thresh)
            if self.plot:
                gender_obj.distribution_plot(gender_density, gender_z_scores)
            gender_obj.save()
            if not self.train_mode:
                pb.update(1)

        if not self.train_mode:
            pb.close()

    def get_plot_path(self):
        if self.data_loader is None:
            raise ValueError("Cannot plot: There are no specifications because data_loader is None.")
        plot_path = self.data_loader.specifier.plot_folder
        plot_path.mkdir(parents=True, exist_ok=True)
        return plot_path

    def calculate_z(self):

        columns_to_add = [self.z_score_column, self.density_column]
        all_columns = [f'{alter}_{c_to_add}' for alter in self.data_loader.age_range for c_to_add in columns_to_add]
        all_columns += columns_to_add
        self.data_loader.add_zero_columns(all_columns)

        if not self.train_mode:
            pb = tqdm.tqdm(desc="Scoring data", total=(len(self.data_loader.genders) * len(self.data_loader.knn_range)))
        for gender in self.data_loader.gender_iterator():

            gender_BAG = OutlierKNN(0, gender, self.model_path).load()
            gender_index = self.data_loader.get_gender_index(gender)
            data_to_score = self.data_loader.get_brain_measures(gender_index)

            if data_to_score.shape[0] == 0:
                continue

            for alter in self.data_loader.knn_age_iterator():

                alters_BAG = OutlierKNN(alter, gender, self.model_path).load()
                z_scorer = alters_BAG if self.norm_group == 'age' else gender_BAG

                age_gender_index = self.data_loader.get_age_gender_index(alter, gender)
                if self.train_mode:
                    print(f'scoring {np.sum(age_gender_index):04d} items of age {alter} '
                          f'with gender {gender} | {self.data_loader.specifier.name}')

                if np.any(age_gender_index) and np.sum(age_gender_index) > 0:
                    specific_data_to_score = self.data_loader.get_brain_measures(age_gender_index)

                    alters_density = alters_BAG.neighborhood(specific_data_to_score, fit=False)
                    self.data_loader.data.loc[age_gender_index, self.density_column] = alters_density
                    self.data_loader.data.loc[age_gender_index, self.z_score_column] = z_scorer.z_scores(alters_density)

                gender_density = alters_BAG.neighborhood(data_to_score, fit=False)
                self.data_loader.data.loc[gender_index, f"{alter}_{self.z_score_column}"] = z_scorer.z_scores(gender_density)

                if not self.train_mode:
                    pb.update(1)

            distribution_data = self.data_loader.data.loc[gender_index, self.density_column]
            G_z_score_data = self.data_loader.data.loc[gender_index, self.z_score_column]
            assert np.array_equal(distribution_data.isna(), G_z_score_data.isna())

            if self.plot:
                save_to = self.get_plot_path().joinpath(f"{self.data_loader.specifier.name}_{gender}.png")
                gender_BAG.distribution_plot(distribution_data.dropna(), G_z_score_data.dropna(), save_path=save_to)
        if not self.train_mode:
            pb.close()

    def norm_curves(self):

        columns_to_add = ["curve_density", "curve_z_age", "curve_z_total"]
        self.data_loader.add_zero_columns(columns_to_add)

        pb = tqdm.tqdm(desc=f"Norming curves per age", total=len(self.data_loader.knn_range))
        for gender in [-1]:
            for age in self.data_loader.knn_age_iterator():
                age_index = self.data_loader.get_age_index(age)

                if np.sum(age_index) == 0:
                    pb.update(1)
                    continue
                data = self.data_loader.data.loc[age_index, self.data_loader.z_column_list]

                mdl = OutlierCurveKNN(age, gender, self.model_path, num_neighbors=self.num_neighbors)
                if not self.train_mode:
                    mdl = mdl.load()

                dens_values = mdl.neighborhood(data, fit=self.train_mode)
                self.data_loader.data.loc[age_index, "curve_density"] = dens_values

                z_scores_age = mdl.z_scores(dens_values, fit=self.train_mode)
                self.data_loader.data.loc[age_index, "curve_z_age"] = z_scores_age

                if self.train_mode:
                    mdl.distribution_plot(dens_values, z_scores_age)
                    mdl.save()

                pb.update(1)

        mdl_total = OutlierCurveKNN(0, -1, self.model_path)
        if not self.train_mode:
            mdl_total = mdl_total.load()

        gender_density = self.data_loader.data["curve_density"].values
        gender_z_scores = mdl_total.z_scores(gender_density, fit=self.train_mode)

        if self.train_mode:
            mdl_total.distribution_plot(gender_density, gender_z_scores)
            mdl_total.save()
        self.data_loader.data["curve_z_total"] = gender_z_scores


    