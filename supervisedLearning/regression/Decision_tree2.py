# ###Decision tree (regression)
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor,plot_tree

dataset=pd.read_csv("Salary_Data.csv")
# print(dataset.info())
# print(dataset.head())
# print(dataset.shape)
x=dataset.iloc[:,:-1]
y=dataset.iloc[:,-1]
x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=.20,random_state=30)
# for i in range(1,20):
#     dt = DecisionTreeClassifier(max_depth=i)
#     dt.fit(x_train, y_train)
#     print(dt.score(x_train,y_train)*100,dt.score(x_test,y_test)*100,i)

dt =DecisionTreeRegressor(max_depth=5)
dt.fit(x_train,y_train)
print(dt.score(x_train,y_train)*100 ,dt.score(x_test,y_test)*100)
print(dt.predict([[32,150000]]))
plt.figure(figsize=(30,30))
plot_tree(dt)
plt.show()


