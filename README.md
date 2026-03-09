## Code for the N³ Paper
### Judged by your neighbors: A novel framework for personalized assessment of brain structural aging effects in diverse population


#### Abstract
**Background:** Despite established consensus about the individuality of brain physiology and structural changes, current neuroimaging biomarker paradigms heavily rely on population averages. Here, we define normativity not as a single reference point but as a landscape of permissible configurations arising from diverse physiological manifestations. 

**Methods:**
We introduce the Nearest Neighbor Normativity (N³) framework, designed to parse the natural heterogeneity in brain structural measurements into a diversity-aware biomarker of brain structural decline. Through repeated comparisons within different demographic subgroups, N³ contextualizes an individual’s measurements from several viewpoints along the aging continuum. Relying on local density estimation, it accommodates multiple, shared normative configurations within and across age groups. We use T1-weighted MRI data from 29,883 individuals for training and 7,013 individuals for validation, and benchmark our framework against Brain Age models and Normative Modeling. We evaluate each biomarker’s ability to detect neurodegenerative diseases, using them as representative models of atypical brain structural decline.

**Results:**
In group-level analyses, the N³ biomarker shows the largest effect sizes in the detection of Mild Cognitive Impairment, Alzheimer’s Disease, and Frontotemporal Dementia. Similarly, the N³ biomarker achieves the highest predictive performance in the classification of neurodegenerative diseases on a single subject level. Notably, the N$^3$ estimates remain stable across age and robust to compositional changes in the reference sample. Finally, correlation analyses indicate that it captures distinct and complementary aspects of brain structural variation compared to existing approaches.

**Conclusions:**
Our findings underscore that rethinking normativity assessments to explicitly accommodate natural inter-individual variability can improve the detection of disease signal and advance our collective efforts toward truly personalized patient care.



## Code
### Data Setup

You can provide your data as csv files. All of the files are expected to entail the variables specified in shared.py 
`BRAIN_MEASURES = ["TIV", "GM", "WM", "CSF", "WMH"] `
For all other covariates, you can specify the column names, within a specifications object (see below). Default column names are *age*, *sex* and *site*.

#### Demonstration Data
For simplicity, you can go into the data folder and run the file *create_demo_data.py*.


#### Training Data
Within shared.py setup your normative reference data. 
```
KNN_TRAIN_DATA = DATA_FOLDER.joinpath('merged_studies.csv')
class KNNTrainData(Specifications):

    def __init__(self, name):
        super(KNNTrainData, self).__init__(name)
        self.age_column = 'age'
        self.sex_column = 'sex'
        self.female_identifier = 2

        self.raw_data = KNN_TRAIN_DATA
        self.knn_data = DATA_FOLDER.joinpath("train_knn.csv")
```


#### Test Data 
Please go in to the data folder and setup your data structure. For simplicity, you can go to *data/__init__.py* and provide your DataLoader object there. 
Once you have specified this, you can import your DataLoader object everywhere and the rest is autommated.

```
from shared import DATA_FOLDER, DataLoader, Specifications

OASIS_DATA = DATA_FOLDER.joinpath('oasis3/oasis3_joined.csv')
OASIS_KNN_RESULTS_DATA = DATA_FOLDER.joinpath('oasis3/oasis_knn.csv')

OASIS_SPECIFICATIONS = Specifications('OASIS3')

with OASIS_SPECIFICATIONS as a:
    a.id_column = 'OASISID'
    a.filter_duplicates_by = a.id_column
    a.site = "site"
    a.age_column = 'age at visit'
    a.age_needs_rounding = True
    a.female_identifier = 2
    a.sex_column = 'GENDER'

    a.diagnosis_column = 'diagnosis'
    a.healthy_identifier = 0
    a.disease_dict = {"MCI": 0.5, "AD": 1}
    
    a.raw_data = OASIS_DATA
    a.knn_data = OASIS_KNN_RESULTS_DATA


class OASISDataLoader(DataLoader):

    def __init__(self):
        super().__init__(specifier=OASIS_SPECIFICATIONS)

```


### Training
Once, you setup your data, you can train the algorithm by running *knn/train_knn.py*.

### Testing
For testing, you can use your DataLoader object. 

**Scoring**: To score your data, import your DataLoader and insert it into the list in *knn/apply_knn.py*, then run the file. An extended CSV will be stored into the path you specified. 

**Statistical Anlyses:** To run the statistical analyses, import your DataLoader and insert it into the list in *correlation/correlate_knn.py*, then run the file. Outputs will be given under the *RESULT_PATH* you specified in shared.py, under *correlation*. 

**Machine Learning:** For the Machine Learning analyses, import your DataLoader and insert it into the list in *ml/knn_ml.py*, then run the file. Outputs will be given under the *RESULT_PATH* you specified in *shared.py*. 
