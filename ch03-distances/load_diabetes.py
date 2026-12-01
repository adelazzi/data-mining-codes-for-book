# load_diabetes.py - Listing of Chapter 3, as printed in the book.
# Downloads diabetes.arff from GitHub. The same file is in this repository at
# datasets/small/diabetes.arff; distance_labs.py loads that local copy instead.

import io, urllib.request
import pandas as pd
from scipy.io import arff

url = ("https://raw.githubusercontent.com/renatopp/arff-datasets/"
       "master/classification/diabetes.arff")
text = urllib.request.urlopen(url).read().decode()
records, meta = arff.loadarff(io.StringIO(text))
df = pd.DataFrame(records)
features = df.drop(columns="class")   # preg, plas, pres, skin, insu, mass, pedi, age
print(features.head())
