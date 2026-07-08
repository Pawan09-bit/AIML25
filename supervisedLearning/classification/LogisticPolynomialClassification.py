# logistic classification
# apply PolynomialFeatures  for improve (train & test)score
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import PolynomialFeatures
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from mlxtend.plotting import  plot_decision_regions
import numpy as np


dataset=pd.read_csv("decision_tree_data.csv")
# print(dataset.shape)
# print(dataset.head())
# print(dataset.isnull().sum())
sns.scatterplot(x="Feature1",y="Feature2",data=dataset,hue="Label")
# plt.show()
x=dataset.iloc[:,:-1]
y=dataset.iloc[:,-1]
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=.20,random_state=42)
lr=LogisticRegression()
lr.fit(x_train,y_train)
print("Before polynomial",lr.score(x_train,y_train)*100,lr.score(x_test,y_test)*100)
print(lr.predict([[0.7917250380826646,0.5288949197529045]]))###0.7917250380826646,0.5288949197529045,1
plot_decision_regions(x.to_numpy(),y.to_numpy(),clf=lr)
# plt.show()



pl=PolynomialFeatures()
pl=pl.fit_transform(x)
# print(pl)
x=pd.DataFrame(pl)
# print(x)
x1_train,x1_test,y1_train,y1_test=train_test_split(x,y,test_size=.20,random_state=42)
lr1 =LogisticRegression()
lr1.fit(x1_train,y1_train)
print("After polynomial",lr1.score(x1_train,y1_train)*100,lr1.score(x1_test,y1_test)*100)


