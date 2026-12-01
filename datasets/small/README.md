## 1. Pima Indians Diabetes Database (Health)
- Domain: Health, Medicine  
- Task: Binary classification — predict onset of diabetes  
- Description: Diagnostic measurements (pregnancies, glucose, blood pressure, skin thickness, insulin, BMI, diabetes pedigree function, age).  
- Instances: 768  
- Features: 8 numeric predictive attributes  
- File: `diabetes.arff` (Weka ARFF format; attributes `preg, plas, pres, skin, insu, mass, pedi, age` and `class` = `tested_negative` / `tested_positive`)  
- Used in: Chapter 3 labs (`ch03-distances/distance_labs.py`), PCA (`ch02-preprocessing/pca.py`), Gaussian Naive Bayes (`ch06-naive-bayes/lab6_4_6_5.py`)  
- Load it with `pd.DataFrame(scipy.io.arff.loadarff("datasets/small/diabetes.arff")[0])`  
- Source: https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database (ARFF copy: https://github.com/renatopp/arff-datasets)  
- Notes: Common benchmarking dataset; verify Kaggle page for license and citation.

## 2. Iris Plants Dataset (Biology / Botany)
- Domain: Biology  
- Task: Multi-class classification (3 species); also used for clustering and visualization  
- Description: Sepal and petal length/width measurements for three Iris species (Setosa, Versicolour, Virginica).  
- Instances: 150  
- Features: 4 numeric predictive attributes  
- File: `iris.arff` (the labs use scikit-learn's built-in `load_iris()`, which is the same data)  
- Source (direct): https://storm.cis.fordham.edu/~gweiss/data-mining/weka-data/iris.arff  
- Notes: Classic, small, clean dataset ideal for tutorials and quick experiments.  

Check each source page for licensing and citation details.
