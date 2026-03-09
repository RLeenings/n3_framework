from shared import DATA_FOLDER, Specifications, DataLoader

DT_DATA = DATA_FOLDER.joinpath('test/disease_data.csv')
DT_KNN_DATA = DATA_FOLDER.joinpath('test/disease_data_knn.csv')

DEMOTEST_SPEC = Specifications('DemoTest')

with DEMOTEST_SPEC as a:
    a.age_column = 'age'
    a.age_needs_rounding = False

    a.female_identifier = 1
    a.sex_column = 'sex'
    a.site = 'site'

    a.diagnosis_column = 'label'
    a.healthy_identifier = 0
    a.disease_dict = {"D1": 1, "D2": 2, "D3": 3}    

    a.raw_data = DT_DATA
    a.knn_data = DT_KNN_DATA


class DemoTestDataLoader(DataLoader):

    def __init__(self):
        super().__init__(specifier=DEMOTEST_SPEC)