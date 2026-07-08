#bagging model for regression dataset
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import BaggingRegressor,RandomForestRegressor
dataset=pd.read_csv("placement.csv")
x=dataset.iloc[:,:-1]
y=dataset.iloc[:,-1]
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=.20,random_state=62)
br=BaggingRegressor(estimator=LinearRegression(),n_estimators=20)
br.fit(x_train,y_train)
print("Bagging Regressor",br.score(x_train,y_train)*100,br.score(x_test,y_test)*100)
rf=RandomForestRegressor(n_estimators=20)
rf.fit(x_train,y_train)
print("Random Forest  Regressor:",rf.score(x_train,y_train)*100,rf.score(x_test,y_test)*100)
print(dataset.shape)