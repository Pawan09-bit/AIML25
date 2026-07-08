import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix,recall_score,precision_score,f1_score


dataset=pd.read_csv("cancer_patient_data_sets.csv")
# print(dataset.head())
# print(dataset.shape)
# print(dataset.isnull().sum())
# print(dataset.info())
dataset.drop(columns=["index","Patient Id"],inplace=True)
# print(dataset.shape)
x=dataset.iloc[:,:-1]
y=dataset.iloc[:,-1]
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=.20,random_state=42)
lr=LogisticRegression(max_iter=1001)
lr.fit(x_train,y_train)
# print(lr.score(x_train,y_train)*100,lr.score(x_test,y_test)*100)

cm=confusion_matrix(y_test,lr.predict(x_test))
# print(cm)

sns.heatmap(cm,annot=True)
# plt.show()

print(recall_score(y_test,lr.predict(x_test),average='micro')*100)
print(precision_score(y_test,lr.predict(x_test),average='macro')*100)
print(f1_score(y_test,lr.predict(x_test),average='weighted')*100)

######################################################################## practice at another dataset
######################################################################
###############################################################
import pandas as pd
import  matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix,f1_score,recall_score,precision_score
from sklearn.preprocessing import OrdinalEncoder


pd.set_option("display.max_columns",None)
pd.set_option("display.width",1000)
dataset= pd.read_csv("survey lung cancer - Copy.csv")
# print(dataset.head())
# print(dataset.shape)
# print(dataset.info())
oec=OrdinalEncoder(categories=[["F","M"]])
dataset["New_GENDER"]=oec.fit_transform(dataset[['GENDER']])
dataset["NEW_LUNG_CANCER"]=dataset[['LUNG_CANCER']]
dataset.drop(columns=["GENDER","LUNG_CANCER"],inplace=True)
# print(dataset.head())

x=dataset.iloc[:,:-1]
y=dataset.iloc[:,-1]

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=.20,random_state=42)
lr=LogisticRegression(max_iter=311)
lr.fit(x_train,y_train)
print(lr.score(x_train,y_train)*100,lr.score(x_test,y_test)*100)#92.71255060728745 96.7741935483871


cm=confusion_matrix(y_test,lr.predict(x_test))
# print(cm)
sns.heatmap(cm,annot=True)
plt.show()

print(precision_score(y_test,lr.predict(x_test),average='micro')*100)
print(recall_score(y_test,lr.predict(x_test),average='weighted')*100)
print(f1_score(y_test,lr.predict(x_test),average='macro')*100)
