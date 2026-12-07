import pickle

import pandas as pd
from sklearn import model_selection
from sklearn.linear_model import LogisticRegression

dataframe = pd.read_csv("diabetes.csv")
array = dataframe.values
X = array[:, 0:8]
Y = array[:, 8]

X_train, X_test, Y_train, Y_test = model_selection.train_test_split(
    X, Y, test_size=0.33, random_state=7
)

model = LogisticRegression(solver="lbfgs", max_iter=1000)
model.fit(X_train, Y_train)

filename = "finalized_model.sav"
with open(filename, "wb") as f:
    pickle.dump(model, f)

with open(filename, "rb") as f:
    loaded_model = pickle.load(f)

print(loaded_model.score(X_test, Y_test))
