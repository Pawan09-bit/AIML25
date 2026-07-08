##Logistic Regression for multiclass classification
import pandas as pd
import matplotlib.pyplot as plt
import  seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

dataset=pd.read_csv("iris.csv")
# print(dataset.head())
# print(dataset.shape)
# print(dataset.isnull().sum())
# print(dataset["species"].value_counts())
# print(dataset["species"].unique())

sns.pairplot(data=dataset)
# plt.show()
x=dataset.iloc[:,:-1]
y=dataset.iloc[:,-1]
x_train,x_test,y_train,y_test =train_test_split(x,y,test_size=.20,random_state=42)
lr=LogisticRegression(multi_class="ovr")
lr.fit(x_train,y_train)
print("multi class : ovr",lr.score(x_train,y_train)*100,lr.score(x_test,y_test)*100)
# print(x_test,y_test)
# print(lr.predict([[ 6.0,2.9,4.5,1.5]]))
lr1=LogisticRegression(multi_class="multinomial")
lr1.fit(x_train,y_train)
print("multi class : multinomial",lr1.score(x_train,y_train)*100,lr1.score(x_test,y_test)*100)

