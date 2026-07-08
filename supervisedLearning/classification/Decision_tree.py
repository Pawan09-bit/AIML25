#Decision Tree Classifier
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from mlxtend.plotting import plot_decision_regions
from sklearn.tree import DecisionTreeClassifier ,plot_tree


dataset=pd.read_csv("Social_Network_Ads.csv")
# print(dataset.head())
# print(dataset.shape)
# print(dataset.info())
# print(dataset.isnull().sum())
x=dataset.iloc[:,:-1]
y=dataset.iloc[:,-1]
# print(x,y)
# sns.scatterplot(x="Age",y="EstimatedSalary",data=dataset,hue="Purchased")
# plt.show()
x_train,x_test ,y_train,y_test=train_test_split(x,y,test_size=.20,random_state=42)
# for i in range(1,20):
#     dt = DecisionTreeClassifier(max_depth=i)
#     dt.fit(x_train, y_train)
#     print(dt.score(x_train,y_train)*100,dt.score(x_test,y_test)*100,i)
#
dt=DecisionTreeClassifier(max_depth=4)
dt.fit(x_train,y_train)
# plot_decision_regions(x.to_numpy(),y.to_numpy(),clf=dt)
# plt.show()
# print(dt.score(x_train,y_train)*100,dt.score(x_test,y_test)*100)
# print(dt.predict([[25,33000]]))#25,33000,0
plt.figure(figsize=(30,30))
plot_tree(dt)
plt.savefig("dt.png")
plt.show()


