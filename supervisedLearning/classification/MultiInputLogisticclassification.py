###MULTI LOGISTIC CLASSIFICATION
#logistic classification for single input

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from mlxtend.plotting import  plot_decision_regions
import numpy as np
pd.set_option("display.max_columns",None)
pd.set_option("display.width",1000)
dataset=pd.read_csv("placement_data_large.csv")
# print(dataset.head())
# print(dataset.shape)
# print(dataset.isnull().sum())

sns.scatterplot(x="CGPA",y="Score",data=dataset ,hue="Placed") #hue is use differentiate input and output
# plt.show()

x=dataset.iloc[:,:-1]
y=dataset.iloc[:,-1]
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=.20,random_state=42)
lr=LogisticRegression()
lr.fit(x_train,y_train)
# print(lr.score(x_train,y_train)*100,lr.score(x_test,y_test)*100)
# print(x_test,y_test)
print(lr.predict([[9.02 ,76]]))#1  1

plot_decision_regions(x.to_numpy(),y.to_numpy(),clf=lr)
# plt.show()
# print(lr.intercept_)
# print(lr.coef_)
# xinput=(3.06083325)*(9.02)+(0.04277105)*(76)+(-25.22268978)
# ypred=1/(1+(2.71828)**(-xinput))
# print(np.round(ypred))
