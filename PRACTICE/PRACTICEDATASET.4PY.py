import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from nltk import DecisionTreeClassifier
from sklearn.preprocessing import OrdinalEncoder,OneHotEncoder,PolynomialFeatures
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier, VotingClassifier, RandomForestClassifier,BaggingClassifier
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import confusion_matrix,r2_score,mean_squared_error,mean_absolute_error
from sklearn.naive_bayes import GaussianNB, BernoulliNB
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from soupsieve.util import lower


pd.set_option("display.width",None)
pd.set_option("display.max_columns",1000)
pd.set_option("display.max_rows",1000)
dataset=pd.read_csv("spotify_churn_dataset.csv")
# sns.boxplot(x="ads_listened_per_week",data=dataset)#ads_listened_per_week
# plt.show()
print(dataset.head(10))
q1=dataset["ads_listened_per_week"].quantile(0.25)
q3=dataset["ads_listened_per_week"].quantile(0.75)
iqr=q3-q1
lower_bound=q1-(1.5*iqr)
upper_bound=q3+(1.5*iqr)
dataset=dataset[(dataset["ads_listened_per_week"]>=lower_bound)&(dataset["ads_listened_per_week"]<upper_bound)]
# sns.boxplot(x="ads_listened_per_week",data=dataset)#ads_listened_per_week
# plt.show()
print(dataset.duplicated())
dataset.drop_duplicates(inplace=True)
print(dataset.shape)
print(dataset.isnull().sum())
print(dataset['gender'].unique())
print(dataset['country'].unique())
oec=OrdinalEncoder(categories=[['Female' ,'Other', 'Male']])
dataset['gender']=oec.fit_transform(dataset[['gender']])
oec=OrdinalEncoder(categories=[['Free', 'Family', 'Premium' ,'Student']])
dataset['subscription_type']=oec.fit_transform(dataset[['subscription_type']])
oec=OrdinalEncoder(categories=[['Desktop' ,'Web' ,'Mobile']])
dataset['device_type']=oec.fit_transform(dataset[['device_type']])
oec=OrdinalEncoder(categories=[['CA', 'DE' ,'AU' ,'US' ,'UK', 'IN' ,'FR', 'PK']])
dataset['country']=oec.fit_transform(dataset[['country']])
on=OneHotEncoder()
print(dataset.duplicated())
dataset.drop_duplicates(inplace=True)
print(dataset.head(10))


x=dataset.drop(['is_churned'],axis=1)
y=dataset['is_churned']
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=.20,random_state=30)

#this is not useful
# y_pred=dt.predict(x_test)
# print("R2 Score:",r2_score(y_pred,y_test)*100)
# print("MAE:",mean_absolute_error(y_pred,y_test)*100)
# print("MSE:",mean_squared_error(y_pred,y_test)*100)
dt=DecisionTreeClassifier(max_depth=5, min_samples_split=10, min_samples_leaf=5, random_state=30)
dt.fit(x_train,y_train)
print("Decision Tree classifier",dt.score(x_train,y_train)*100,dt.score(x_test,y_test)*100)
plt.figure(figsize=(30,30))
plot_tree(dt)
plt.show()
gnb=GaussianNB()
gnb.fit(x_train,y_train)
print("GaussianNB:",gnb.score(x_train,y_train)*100,gnb.score(x_test,y_test)*100)
bn=BernoulliNB()
bn.fit(x_train,y_train)
print("BernoulliNB:",bn.score(x_train,y_train)*100,bn.score(x_test,y_test)*100)
svc=SVC()
svc.fit(x_train,y_train)
print("Support Vector Classifier:",svc.score(x_train,y_train)*100,svc.score(x_test,y_test)*100)
li=[("dt",DecisionTreeClassifier()),("sv1",SVC()),("gb",GaussianNB())]
vc=VotingClassifier(li)
vc.fit(x_train,y_train)
print("Voting Classifier:",vc.score(x_train,y_train)*100,vc.score(x_test,y_test)*100)
rf=RandomForestClassifier(n_estimators=20)
rf.fit(x_train,y_train)
print("Random Forest",rf.score(x_train,y_train)*100,rf.score(x_test,y_test)*100)
bg=BaggingClassifier(estimator=SVC(),n_estimators=20)
bg.fit(x_train,y_train)
print("Bagging Classifier",bg.score(x_train,y_train)*100,bg.score(x_test,y_test)*100)
cm=confusion_matrix(y_test,dt.predict(x_test))
print(cm)

kn=KNeighborsClassifier(n_neighbors=4,p=1)
kn.fit(x_train,y_train)
print("KNeighborsClassifier:",kn.score(x_train,y_train)*100 ,kn.score(x_test,y_test)*100)
lr=LinearRegression()
lr.fit(x_train,y_train)
print("Linear Regression Before polynomial:",lr.score(x_train,y_train)*100,lr.score(x_test,y_test)*100)
pl=PolynomialFeatures()
pl=pl.fit_transform(x)
x=pd.DataFrame(pl)
x1_train,x1_test,y1_train,y1_test=train_test_split(x,y,test_size=.20,random_state=30)
lr1=LinearRegression()
lr1.fit(x1_train,y1_train)
print("Linear Regression After polynomial:",lr1.score(x1_train,y1_train)*100,lr1.score(x1_test,y1_test)*100)
lg=LogisticRegression(multi_class="ovr")
lg.fit(x1_train,y1_train)
print("Logistic Regression : multi class : ovr",lg.score(x1_train,y1_train)*100,lg.score(x1_test,y1_test)*100)
lg1=LogisticRegression(multi_class="multinomial")
lg1.fit(x1_train,y1_train)
print("Logistic Regression : multi class : multinomial",lg1.score(x1_train,y1_train)*100,lg1.score(x1_test,y1_test)*100)
