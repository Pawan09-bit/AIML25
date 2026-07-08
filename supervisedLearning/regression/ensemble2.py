#enemble regression model
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import VotingRegressor

dataset=pd.read_csv("placement.csv")
x=dataset.iloc[:,:-1]
y=dataset.iloc[:,-1]
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=.20,random_state=62)
lr=LinearRegression()
lr.fit(x_train,y_train)
print("Linear Regression:",lr.score(x_train,y_train)*100,lr.score(x_test,y_test)*100)
sv=SVR()
sv.fit(x_train,y_train)
print("Support Vector Regression:",sv.score(x_train,y_train)*100,sv.score(x_test,y_test)*100)
dt=DecisionTreeRegressor()
dt.fit(x_train,y_train)
print("Decision Tree Regression:",dt.score(x_train,y_train)*100,dt.score(x_test,y_test)*100)
li=[("lr",LinearRegression()),("dt",DecisionTreeRegressor()),("sv",SVR())]
vr=VotingRegressor(li)
vr.fit(x_train,y_train)
print("Voting Regression:",vr.score(x_train,y_train)*100,vr.score(x_test,y_test)*100)
prd={"lr":lr.predict(x_test),"dt":dt.predict(x_test),"sv":sv.predict(x_test),"vr":vr.predict(x_test)}
print(pd.DataFrame(prd))
#  1.907444  1.995000  1.861447  1.921297
print((1.907444+  1.995000 + 1.861447)/3)
