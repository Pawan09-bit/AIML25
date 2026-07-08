import pandas as pd
import matplotlib.pyplot as plt
import  seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix,recall_score,precision_score,f1_score
dataset=pd.read_csv("placement_data_large.csv")
# print(dataset.head())
# print(dataset.shape)
# print(dataset.isnull().sum())

x=dataset.iloc[:,:-1]
y=dataset.iloc[:,-1]
x_train,x_test,y_train,y_test =train_test_split(x,y,test_size=.20,random_state=42)
lr=LogisticRegression()
lr.fit(x_train,y_train)
# print(lr.score(x_train,y_train)*100,lr.score(x_test,y_test)*100)

cm = confusion_matrix(y_test,lr.predict(x_test))
# print(cm)

sns.heatmap(cm,annot=True)
# plt.show()

print(recall_score(y_test,lr.predict(x_test))*100)
print(precision_score(y_test,lr.predict(x_test))*100)
print(f1_score(y_test,lr.predict(x_test))*100)