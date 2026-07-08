# /REGRESSION
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import  OrdinalEncoder ,StandardScaler
from sklearn.model_selection import train_test_split, LeaveOneOut, KFold, cross_val_score, LeavePOut
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score,mean_squared_error ,mean_absolute_error
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
from sklearn.ensemble import VotingRegressor ,BaggingRegressor ,RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor
pd.set_option("display.width",None)
pd.set_option("display.max_columns",1000)
pd.set_option("display.max_rows",1000)
dataset=pd.read_csv("insurance.csv")
# print(dataset.head())
# print(dataset.shape)
# print(dataset.info())
# print(dataset.isnull().sum())
# print(dataset.select_dtypes (include=["int64","float64"]))
# print(dataset.describe())
# print(dataset['charges'].unique())
oec=OrdinalEncoder(categories=[['female' ,'male']])
dataset["New_sex"]=oec.fit_transform(dataset[["sex"]])
print(dataset.drop("sex",axis=1,inplace=True))
oec=OrdinalEncoder(categories=[['yes','no']])
dataset["New_smoker"]=oec.fit_transform(dataset[["smoker"]])
print(dataset.drop("smoker",axis=1,inplace=True))
oec=OrdinalEncoder(categories=[['southwest' ,'southeast' ,'northwest', 'northeast']])
dataset["New_region"]=oec.fit_transform(dataset[["region"]])
print(dataset.drop("region",axis=1,inplace=True))
ss=StandardScaler()
dataset["Scaler_charges"]=ss.fit_transform(dataset[["charges"]])
print(dataset.drop("charges",axis=1,inplace=True))
# print(dataset.head())
plt.figure(figsize=(10,6))
# sns.heatmap(dataset.corr(),annot=True,cmap="coolwarm")
# plt.title("correlation Heatmap")
# sns.scatterplot(x="bmi",y="Scaler_charges",data=dataset,hue="New_smoker")
# plt.title("BMI vs charges (colores by smoker)")
# sns.histplot(dataset['Scaler_charges'],bins=30,kde=True)
# plt.title("Distribution of charges")
# sns.boxplot(x="New_smoker",y="Scaler_charges",data=dataset)
# plt.title("Charges by Smoker Status")
# sns.pairplot(dataset[["age","bmi","children","Scaler_charges","New_sex","New_smoker","New_region"]],
             # hue="New_smoker")
# plt.show()
x=dataset.drop(["Scaler_charges"],axis=1)
y=dataset["Scaler_charges"]
x_train ,x_test,y_train,y_test=train_test_split(x,y,test_size=.20,random_state=42)
lr=LinearRegression()
lr.fit(x_train ,y_train)
y_pred=lr.predict(x_test)
# print(lr.score(x_test,y_test)*100,lr.score(x_train,y_train)*100)
print("R2 Score:",r2_score(y_pred,y_test)*100)
print("MAE:",mean_absolute_error(y_pred,y_test)*100)
print("MSE:",mean_squared_error(y_pred,y_test)*100)
# Lo=LeaveOneOut()
# for train,test in Lo.split(x,y):
#     # print(train,test)
#
# Lp=LeavePOut(p=2)
# for train,test in Lp.split(x,y):
#     # print(train,test)

# kf=KFold(n_splits=5)
# for train ,test in kf.split(x, y):
#     print(train, test)
#
# lr=cross_val_score(LinearRegression(),x,y,cv=5)*100
# print(np.sort(lr))
# lr=cross_val_score(LinearRegression(),x,y,cv=KFold(n_splits=5))*100
# print(np.sort(lr))
# lr=cross_val_score(LinearRegression(),x,y,cv=LeavePOut(p=2))*100
# print(np.sort(lr))
print("Linear Regression",lr.score(x_train,y_train)*100,lr.score(x_test,y_test)*100)
dt=DecisionTreeRegressor(max_depth=5)
dt.fit(x_train,y_train)
print("DecisionTreeRegressor ",dt.score(x_train,y_train)*100,dt.score(x_test,y_test)*100)
sv=SVR()
sv.fit(x_train,y_train)
print("Support vector regression",sv.score(x_train,y_train)*100,sv.score(x_test,y_test)*100)
li=[("lr",LinearRegression()),("sv",SVR()),("dt",DecisionTreeRegressor())]
vr=VotingRegressor(li)
vr.fit(x_train,y_train)
print("Voting Regressor",vr.score(x_train,y_train)*100,vr.score(x_test,y_test)*100)

br=BaggingRegressor(estimator=LinearRegression(),n_estimators=20)
br.fit(x_train,y_train)
print("Bagging Regressor",br.score(x_train,y_train)*100,br.score(x_test,y_test)*100)
rf=RandomForestRegressor(n_estimators=20)
rf.fit(x_train,y_train)
print("Random Forest  Regressor:",rf.score(x_train,y_train)*100,rf.score(x_test,y_test)*100)
sv1=SVR(kernel="linear")
sv1.fit(x_train,y_train)
print("Support vector regression",sv1.score(x_train,y_train)*100,sv1.score(x_test,y_test)*100)
knn=KNeighborsRegressor(n_neighbors=4)
knn.fit(x_train,y_train)
print("KNeighborsRegressor",knn.score(x_train,y_train)*100 ,knn.score(x_test,y_test)*100)
print(dataset.head(10))
print(lr.coef_)
print(lr.intercept_)

coefs = np.array([ 2.12346935e-02,  2.77379627e-02, 3.51156072e-02, -1.55230928e-03,
                  -1.95347961e+00 , 2.24100287e-02])
features = np.array([[37], [29.830], [2], [1.0], [1.0], [3.0]])
intercept = -0.1968581629865378

y1=2.12346935e-02*37+ 2.77379627e-02*29.830+3.51156072e-02*2+-1.55230928e-03*1.0+-1.95347961e+00*1.0+2.24100287e-02*3.0+-0.1968581629865378
y2 = np.matmul(coefs, features) + intercept
print("Manual Prediction:", y2)#-0.567017 ans is -0.40132169
print("Manual Prediction:", y1)
y_predict=lr.predict(x)
