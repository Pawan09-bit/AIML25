# ensemble classifier model
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import VotingClassifier
x,y=make_moons(n_samples=1000,noise=.2)
df={"x1":x[:,0],"x2":x[:,1],"y":y}
dataset=pd.DataFrame(df)
# print(dataset)
# sns.scatterplot(x="x1",y="x2",data=dataset,hue="y")
# plt.show()
x_a=dataset.iloc[:,:-1]
y_a=dataset.iloc[:,-1]
x_train,x_test,y_train,y_test=train_test_split(x_a,y_a,test_size=.2,random_state=42)
dt=DecisionTreeClassifier()
dt.fit(x_train,y_train)
print("Decision Tree Classifier:",dt.score(x_train,y_train)*100,dt.score(x_test,y_test)*100)
sv= SVC()
sv.fit(x_train,y_train)
print("Support Vector Classifier:",sv.score(x_train,y_train)*100,sv.score(x_test,y_test)*100)
gnb=GaussianNB()
gnb.fit(x_train,y_train)
print("GaussianNB:",gnb.score(x_train,y_train)*100,gnb.score(x_test,y_test)*100)
li=[("dt1",DecisionTreeClassifier()),("sv1",SVC()),("gb",GaussianNB())]
vc=VotingClassifier(li,weights=[8,10,6])
vc.fit(x_train,y_train)
print("Voting classifier:",vc.score(x_train,y_train)*100,vc.score(x_test,y_test)*100)
prd={"dt":dt.predict(x_test),"sv":sv.predict(x_test),"gnb":gnb.predict(x_test),"vc":vc.predict(x_test)}
print(pd.DataFrame(prd))
