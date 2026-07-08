#multi linear regression
#y=m1x1+m2x2+m3x3+........mnxn+c
from statistics import LinearRegression

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression



dataset = pd.read_csv("Salary_Data.csv")
# print(dataset.shape)
# print(dataset.head())
x=dataset.iloc[:,:-1]
y=dataset.iloc[:,-1]
print(x.ndim,y.ndim)
print(x.columns)

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=.25,random_state=30)
# sns.pairplot(data=dataset) # multiple columns use pairplot
# sns.heatmap(data=dataset.corr(),annot=True)
# plt.show()
lr=LinearRegression()
lr.fit(x_train,y_train)
# print(lr.predict([[2.2,22.2]]))#2.2,22.2,39891
# print(lr.score(x_test,y_test)*100)
# print(lr.score(x_train,y_train)*100)
print(lr.coef_)#6075.67255578 2016.19599821
print(lr.intercept_)#-11887.440324431678
y=6075.67255578*4 + 2016.19599821*24 +(-11887.440324431678)
print(y)
print(lr.predict([[4,24]]))#4,24,56957




