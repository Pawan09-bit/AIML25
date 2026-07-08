#  Simple Linear regression (one input column and one output column)
# it works with numeric data

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

pd.set_option("display.max_columns",None)
pd.set_option("display.width",1000)
dataset =pd.read_csv("placement.csv")
# print(dataset)
# print(dataset.head())
# print(dataset.shape)
x=dataset[["cgpa"]] # input 2d array because input contain more than 1 column
y =dataset["package"] # output 1d array because output contain only 1 column(fix)
# sns.scatterplot(x="cgpa",y="package",data =dataset)
# plt.show()
x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=42)
# print(dataset.shape)
# print(x_train.shape,y_train.shape)
# print(x_test.shape,y_test.shape)
lr =LinearRegression()
lr.fit(x_train,y_train)
# print(lr.predict([[10]]))
# print(lr.score(x_test,y_test)*100)
# print(lr.score(x_train,y_train)*100 )
#y =mx+c
print(lr.coef_)#m
print(lr.intercept_)#c
y=0.57425647*6.89+(-1.0270069374542108)
print(y)
y_predict=lr.predict(x)
print(y_predict)

sns.scatterplot(x="cgpa",y="package",data=dataset,label="Original")
plt.plot(dataset["cgpa"],y_predict,label="Predicated",color="red") # this is using to draw vertical & horizontal line
plt.legend()
plt.show()































