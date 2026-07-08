# logistic classification for single input
#classifaction - logisticRegression(the data is classify easily .ex :- (M,F),(T,F),(0,1))
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import numpy as np
pd.set_option("display.max_columns",None)
pd.set_option("display.width",1000)
dataset =pd.read_csv("Social_Network_Ads.csv")
# print(dataset.shape)
# print(dataset.head())
dataset.drop(columns="EstimatedSalary",inplace=True)
# print(dataset.head())
sns.scatterplot(x="Age" ,y ="Purchased",data=dataset)
# plt.show()

x=dataset.iloc[:,:-1]
y=dataset.iloc[:,-1]
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=.20,random_state=42)
lr=LogisticRegression()
lr.fit(x_train,y_train)
# print(lr.score(x_train,y_train)*100 ,lr.score(x_test,y_test)*100)

sns.scatterplot(x="Age",y="Purchased",data=dataset)
sns.lineplot(x="Age", y=lr.predict(x),data=dataset,c="red") # s-like sigmoid curve
# plt.show()
# print(lr.predict([[32]]))#1 0
# print(lr.predict([[29]]))#0 0
print(lr.predict([[45]]))
# print(lr.coef_)
# print(lr.intercept_)
#xinput = y= mx+c ,y=m1x1+m2x2+....+c
xinput=lr.coef_*45+lr.intercept_
#### formula (y=1/1+e^-x) # e= 2.71828
ypred=(1/(1+(2.71828)**(-xinput)))
print(np.round(ypred))



