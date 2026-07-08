# polynomial regression
from statistics import LinearRegression

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import  LinearRegression
from sklearn.preprocessing import PolynomialFeatures

dataset =pd.read_csv("HeightVsWeight.csv")
print(dataset.head())
print(dataset.shape)
print(dataset.info())
print(dataset.isnull().sum())
# sns.boxplot(x=dataset["Height"],data=dataset)# check outliers
# plt.show()
# sns.scatterplot(x="Age",y="Height",data=dataset)
# plt.show()
# sns.pairplot(data=dataset) # find nature the data
# plt.show()
# sns.heatmap(data=dataset.corr(),annot=True) # find the co- relation between data
# plt.show()
x=dataset.iloc[:,:-1]
y=dataset.iloc[:,-1]
pf=PolynomialFeatures(degree=2)
pf.fit(x)
x=pf.transform(x)
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=.20,random_state=30)
lr=LinearRegression()
lr.fit(x_train,y_train)
test=pf.transform([[17]])#17,140
print(lr.predict(test))
print(lr.score(x_train,y_train)*100)
print(lr.score(x_test,y_test)*100)
y_predict=lr.predict(x)
sns.scatterplot(x="Age",y="Height",data =dataset)
plt.plot(dataset["Age"],y_predict,color="red")
# plt.legend(["original","predication"])
# plt.show()

# y=b0+b1x^1+b2x^2+....+c
print(lr.coef_)#0.         -0.53663088    0.01663237
print(lr.intercept_)#144.30868574667952
y=0+(-0.53663088 *16)+(0.01663237*16*16)+144.30868574667952
print(y)
test=pf.transform([[16]])
print(lr.predict(test))
