import pandas as pd
import  matplotlib.pyplot as plt
import  seaborn as sns
from mlxtend.classifier import LogisticRegression
from mlxtend.evaluate import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier ,plot_tree
from sklearn.svm import SVC
from sklearn.ensemble import VotingClassifier ,BaggingClassifier ,RandomForestClassifier
from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import RandomOverSampler
import xgboost as xgb

from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
pd.set_option("display.max_columns",1000)
pd.set_option("display.max_rows",1000)
dataset=pd.read_csv("heart.csv")
# print(type(dataset))
# print(dataset.shape)
print(dataset.head())
# print(dataset.sample(5))
# print(dataset.isnull().sum())#0
# print(dataset.info())
# print(dataset["target"].describe())

# print(dataset["target"].unique()) #0,1
# cor1=dataset.select_dtypes(["int64","float64"]).corr() # this is lie between -1 to +1
# print(cor1)
# sns.heatmap(cor1,annot=True)
# plt.show()
target_temp = dataset.target.value_counts()
# print(target_temp)
# sns.barplot(
#     x=target_temp.index,
#     y=target_temp.values,
#     palette=['red','green']
# )
# plt.xlabel("Target (0 = No, 1 = Yes)")
# plt.ylabel("Number of Patients")
# plt.title("Heart Disease Target Distribution")
# plt.show()

# print(dataset["sex"].unique())
# sns.countplot(x='sex', hue='target', data=dataset, palette='Set2')
# plt.xlabel("Sex (0 = Female, 1 = Male)")
# plt.ylabel("Number of Patients")
# plt.title("Heart Disease by Gender")
# plt.show()

# print(dataset["cp"].unique())
# sns.countplot(x='cp',hue='target',data=dataset ,palette='Set3')
# plt.xlabel("CP")
# plt.ylabel("target")
# plt.title("Heart disease by Cp")
# plt.show()

# print(dataset["fbs"].unique())
# sns.countplot(x='fbs',hue='target',data=dataset ,palette='Set3')
# plt.xlabel("fbs")
# plt.ylabel("target")
# plt.title("Heart disease by fbs")
# plt.show()

# print(dataset["restecg"].unique())
# sns.countplot(x='restecg',hue='target',data=dataset ,palette='Set3')
# plt.xlabel("restecg")
# plt.ylabel("target")
# plt.title("Heart disease by restecg")
# plt.show()
# print(dataset["exang"].unique())
# sns.countplot(x='exang',hue='target',data=dataset ,palette='Set3')
# plt.xlabel("exang")
# plt.ylabel("target")
# plt.title("Heart disease by exang ")
# plt.show()
# print(dataset["slope"].unique())
# sns.countplot(x='slope',hue='target',data=dataset ,palette='Set3')
# plt.xlabel("slope")
# plt.ylabel("target")
# plt.title("Heart disease by slope")
# plt.show()

# print(dataset["ca"].unique())
# sns.countplot(x='ca', hue='target' ,data=dataset ,palette='Set3')
# plt.xlabel("ca")
# plt.ylabel("target")
# plt.title("Heart Disease by ca")
# plt.show()
# print(dataset["thal"].unique())
# sns.countplot(x='thal', hue='target' ,data=dataset ,palette='Set3')
# plt.xlabel("thal")
# plt.ylabel("target")
# plt.title("Heart Disease by thal")
# plt.show()
x=dataset.drop(["target"],axis=1)
y=dataset["target"]
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=.20 ,random_state=42)
lr=LinearRegression()
lr.fit(x_train ,y_train)
print(lr.score(x_test,y_test)*100 ,lr.score(x_train,y_train)*100)
y_pre_lr=lr.predict(x_test)
score_lr = round(accuracy_score(y_pre_lr ,y_test)*100,1)
print("The accuracy score achieved using Logistic Regression is: ",score_lr,"%")

gb=GaussianNB()
gb.fit(x_train ,y_train)
print(gb.score(x_test,y_test)*100 ,gb.score(x_train,y_train)*100)
y_pre_gb=gb.predict(x_test)
score_gb = round(accuracy_score(y_pre_gb ,y_test)*100,1)
print("The accuracy score achieved using NaiveByes GaussianNB is: ",score_gb,"%")

dtc=DecisionTreeClassifier()
dtc.fit(x_train ,y_train)
print(dtc.score(x_test,y_test)*100 ,dtc.score(x_train,y_train)*100)
y_pre_dtc=dtc.predict(x_test)
score_dtc = round(accuracy_score(y_pre_dtc ,y_test)*100,1)
print("The accuracy score achieved using DecisionTreeClassifier is: ",score_dtc,"%")

svc1=SVC()
svc1.fit(x_train ,y_train)
print(svc1.score(x_test,y_test)*100 ,svc1.score(x_train,y_train)*100)
y_pre_svc1=svc1.predict(x_test)
score_svc1 = round(accuracy_score(y_pre_svc1 ,y_test)*100,1)
print("The accuracy score achieved using SVC is: ",score_svc1,"%")



li=[("dt1",DecisionTreeClassifier()),("sv1",SVC()),("gb",GaussianNB())]
vc=VotingClassifier(li,weights=[8,10,6])
vc.fit(x_train,y_train)
print("Voting classifier:",vc.score(x_train,y_train)*100,vc.score(x_test,y_test)*100)

bc=BaggingClassifier()
bc.fit(x_train ,y_train)
print(bc.score(x_test,y_test)*100 ,bc.score(x_train,y_train)*100)
y_pre_bc=bc.predict(x_test)
score_bc= round(accuracy_score(y_pre_bc ,y_test)*100,1)
print("The accuracy score achieved using BaggingClassifier is: ",score_bc,"%")

st=StandardScaler()
x_train = st.fit_transform(x_train)
x_test = st.transform(x_test)
st.fit(x)
x = pd.DataFrame(st.transform(x), columns=x.columns)
x=pd.DataFrame(st.transform(x),columns=x.columns)
kn=KNeighborsClassifier(n_neighbors=4,p=1)
kn.fit(x_train,y_train)
print(kn.score(x_train,y_train)*100 ,kn.score(x_test,y_test)*100)
y_pre_kn=kn.predict(x_test)
score_kn= round(accuracy_score(y_pre_kn ,y_test)*100,1)
print("The accuracy score achieved using NeighborsClassifier is: ",score_kn,"%")

rf=RandomForestClassifier()
rf.fit(x_train ,y_train)
print(rf.score(x_test,y_test)*100 ,rf.score(x_train,y_train)*100)
y_pre_rf=rf.predict(x_test)
score_rf= round(accuracy_score(y_pre_rf ,y_test)*100,1)
print("The accuracy score achieved using RandomForestClassifier is: ",score_rf,"%")

xgb=xgb.XGBClassifier(objective="binary:logistic",)
xgb.fit(x_train ,y_train)
print(xgb.score(x_test,y_test)*100 ,xgb.score(x_train,y_train)*100)
y_pre_xgb=xgb.predict(x_test)
score_xgb= round(accuracy_score(y_pre_rf ,y_test)*100,1)
print("The accuracy score achieved using XGBoost is: ",score_rf,"%")






