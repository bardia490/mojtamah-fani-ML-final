import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelBinarizer 
from sklearn.model_selection import train_test_split
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torch.optim import RMSprop
import lightning as pl
from lightning.pytorch.callbacks.early_stopping import EarlyStopping
from sklearn.preprocessing import StandardScaler

class Project:
    def __init__(self):
        pass

    def preprocess_data(self, name: str):
        data_set_name = "DataSet_train.csv" 
        df = pd.read_csv(data_set_name)
        important_factors = df.drop(labels = ["y"], axis=1) # "previous",
        answers = df["y"]
        new_important_factors = pd.get_dummies(important_factors)
        new_important_factors.drop(labels = ["job_unknown", "education_unknown", "default_no", "housing_no", "loan_no", "poutcome_unknown", "contact_unknown"], axis=1, inplace=True)
        new_important_factors.replace({True : 1, False: 0}, inplace=True)
        answers.replace({"yes":1, "no":0}, inplace=True)
        new_df = pd.concat([new_important_factors, answers], axis=1)
        final_name = name if name != "" else "transformed_"+data_set_name 
        new_df.to_csv(final_name, sep = ',', index=False) # write to a file without the indexes
        print(f"file saved with name {name}")
        print("===================================")

    def train_models(self, name: str):
        data_set_name = "transformed_DataSet_train.csv" 
        df = pd.read_csv(data_set_name)
        xdata = df.drop("y", axis=1)
        ydata = df["y"]
        Xtrain, Xtest, Ytrain, Ytest = train_test_split(xdata, ydata, test_size = 0.2, random_state=42)

        # normalize the age, balance and duration columns
        scaler = StandardScaler()
        scaler.fit(Xtrain[["age", "balance", "duration"]])
        transformed_columns = scaler.transform(Xtrain[["age", "balance", "duration"]])
        Xtrain = np.array(Xtrain.drop(labels=["age", "balance", "duration"], axis=1))
        Xtrain = np.concatenate([Xtrain, transformed_columns], axis=1) 

        # normalize the age, balance and duration columns using the same normalizer fitted on the train data on the test data
        test_transformed_columns = scaler.transform(Xtest[["age", "balance", "duration"]])
        Xtest = np.array(Xtest.drop(labels=["age", "balance", "duration"], axis=1))
        Xtest = np.concatenate([Xtest, test_transformed_columns], axis=1) 

        models = [ExtraTreesClassifier(n_estimators=300, class_weight="balanced"), RandomForestClassifier(n_estimators=300, class_weight="balanced")]
        for model in models:
            model.fit(Xtrain,Ytrain)
            self.create_report(model, Xtest, Ytest, model.__class__.__name__)
            print(f"and the model accuray is: {model.score(Xtest,Ytest)}")
        print("training complete")
        print("===================================")

    def create_report(self, model, xtest, ytest, model_name):
        y_pred = model.predict(xtest)
        cr = classification_report(ytest, y_pred)
        print(f"classification report for the model: {model_name} is as follows: \n{cr}")

project = Project()
options = ["preprocessing the data", "training the models", "training the neural network"]

run = True
while run:
    for index, option in enumerate(options):
        print(f"press key {index+1} for {option}")
    print("pressing any other key will exit the program")
    print("please enter you're input:", end=" ")
    user_input = input()
    match user_input:
        case "1":
            print("do you want to name the final file name? [for default name press Enter]")
            name = input()
            project.preprocess_data(name)
        case "2":
            print("do you want to name the final file name? [for default name press Enter]")
            name = input()
            project.train_models(name)
        case "3":
            project.train_nn()
        case _:
            print("program is exiting")
            run = False

