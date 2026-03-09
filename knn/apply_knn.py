from data import DemoTestDataLoader
from knn import KNNProjection
from ml.knn_brainage import apply_svm_brain_age


def score_data():
    for dl in [
             DemoTestDataLoader
               ]:
        data_loader = dl()
        data_loader.load_data(data_spec='raw_data')

        knn_projector = KNNProjection(data_loader=data_loader)
        knn_projector.run()        
        # apply_svm_brain_age(data_loader)



if __name__ == '__main__':
    score_data()








