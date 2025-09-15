import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelBinarizer 

df = pd.read_csv("DataSet_train.csv")
job_col = np.array(df["job"])
one_hot_encoder = LabelBinarizer()
transformed_job_col = one_hot_encoder.fit_transform(job_col)
classes = one_hot_encoder.classes_
new_dict = {}
for index, class_name in enumerate(classes):
    print(transformed_job_col[:,index])
    new_dict[class_name] = transformed_job_col[:,index]
keys = list(new_dict.keys())
print("==========================")
print(pd.DataFrame(new_dict))
#print(transformed_job_col)
#print(one_hot_encoder.classes_.shape)

#df = pd.read_csv("DataSet_test.csv")
#print(df)
#df.info()
#first_ten_rows = df.iloc[0:10]
#print(first_ten_rows)
