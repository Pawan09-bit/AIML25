##########
###HyperParameter
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import GridSearchCV,RandomizedSearchCV
dataset=pd.read_csv("Salary_Data_parameter.csv")
# print(dataset.head())
# print(dataset.shape)
# print(dataset.isnull().sum())
dataset["Years of Experience"]=dataset["Years of Experience"].fillna(dataset["Years of Experience"].mean())
dataset["Salary"]=dataset["Salary"].fillna(dataset["Salary"].mean())
# print(dataset.isnull().sum())
x=dataset[["Years of Experience"]]
y=dataset["Salary"]

x_train ,x_test ,y_train ,y_test =train_test_split(x,y,test_size=.20,random_state=42)
dt=DecisionTreeRegressor()
dt.fit(x_train,y_train)
print("Before Hyperparameter",dt.score(x_train,y_train)*100 ,dt.score(x_test ,y_test)*100)

df = {"criterion": ["squared_error", "friedman_mse", "absolute_error", "poisson"],
      "splitter": ["best", "random"],
      "max_depth": [i for i in range(2,20)]}
gr=GridSearchCV(DecisionTreeRegressor(),param_grid=df)
gr.fit(x_train,y_train)
print("With GridsearchCv",gr.score(x_train,y_train)*100 ,gr.score(x_test ,y_test)*100)
print(gr.best_params_)
print(gr.best_score_)
# {'criterion': 'squared_error', 'max_depth': 6, 'splitter': 'best'}

rs=RandomizedSearchCV(DecisionTreeRegressor(),param_distributions=df ,n_iter=20)
rs.fit(x_train,y_train)
print("With RandomizedSearchCV",rs.score(x_train,y_train)*100 ,rs.score(x_test ,y_test)*100)
print(rs.best_score_)
print(rs.best_params_)
# {'splitter': 'best', 'max_depth': 6, 'criterion': 'friedman_mse'}




