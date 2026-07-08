
### IMBALANCING DATASET ,random under sampling , random over sampling
import pandas as  pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import RandomOverSampler
dataset =pd.read_csv("Social_Network_Ads.csv")
# print(dataset.head())
# print(dataset.shape)
# print(dataset.isnull().sum())

##check imbalancing
# print(dataset["Purchased"].value_counts())
x=dataset.iloc[:,:-1]
y=dataset.iloc[:,-1]
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=.20,random_state=42)
lr=LogisticRegression()
lr.fit(x_train,y_train)
print(lr.score(x_train,y_train)*100,lr.score(x_test,y_test)*100)
# print(x_test,y_test)
# print(lr.predict([[59,88000]]))

##### RANDOM UNDER SAMPLING
ru=RandomUnderSampler ()
ru_x, ru_y = ru.fit_resample(x,y)
# print(ru_x.value_counts(),ru_y.value_counts())
x_train1,x_test1,y_train1,y_test1=train_test_split(ru_x,ru_y,test_size=.20,random_state=42)
lr1=LogisticRegression()
lr1.fit(x_train1,y_train1)
print("RANDOM UNDER SAMPLING",lr1.score(x_train1,y_train1)*100,lr1.score(x_test1,y_test1)*100)
# print(lr1.predict([[47,30000]]))


#### RANDOM OVER SAMPLING
ro=RandomOverSampler()
ro_x,ro_y=ro.fit_resample(x,y)
print(ro_x.value_counts(),ro_y.value_counts())
x_train2,x_test2,y_train2,y_test2=train_test_split(ro_x,ro_y,test_size=.20,random_state=42)
lr2 =LogisticRegression()
lr2.fit(x_train2,y_train2)
print("RANDOM OVER SAMPLING",lr2.score(x_train2,y_train2)*100 ,lr2.score(x_test2,y_test2)*100)
print(lr2.predict([[47,30000]]))



##########################################################
############################################################ Real time practice another dataset
###########################################################

# import pandas as pd
# import matplotlib.pyplot as plt
# import seaborn as sms
# from  sklearn.model_selection import train_test_split
# from sklearn.linear_model import LogisticRegression
# from imblearn.under_sampling import  RandomUnderSampler
# from imblearn.over_sampling import  RandomOverSampler
#
#
# dataset=pd.read_csv("placement_data_large.csv")
# # print(dataset.head())
# # print(dataset.shape)
# # print(dataset.isnull().sum())
# # print(dataset["Placed"].value_counts())
# x=dataset.iloc[:,:-1]
# y=dataset.iloc[:,-1]
# x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=.20,random_state=42)
# lr=LogisticRegression()
# lr.fit(x_train,y_train)
# print(lr.score(x_train,y_train)*100,lr.score(x_test,y_test)*100)
# # print(lr.predict([[9.28,50]])) #1 ,1
#
# ###RANDOM UNDER Sample
# ru=RandomUnderSampler()
# ru_x,ru_y=ru.fit_resample(x,y)
# # print(ru_x.value_counts(),ru_y.value_counts())
# x_train1,x_test1,y_train1,y_test1=train_test_split(ru_x,ru_y,test_size=.20,random_state=42)
# print(lr.score(x_train1,y_train1)*100,lr.score(x_test1,y_test1)*100)
# # print(lr.predict([[9.28,50]]))
#
# ####RANDOM OVER SAMPLE
# ro=RandomOverSampler()
# ro_x,ro_y=ro.fit_resample(x,y)
# # print(ru_x.value_counts(),ru_y.value_counts())
# x_train2,x_test2,y_train2,y_test2=train_test_split(ro_x,ro_y,test_size=.20,random_state=42)
# print(lr.score(x_train2,y_train2)*100,lr.score(x_test2,y_test2)*100)