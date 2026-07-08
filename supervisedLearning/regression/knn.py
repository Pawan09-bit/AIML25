##KNN (Knn regression)
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
dataset=pd.read_csv("Salary_Data.csv")
# print(dataset.head())
# print(dataset.shape)
# print(dataset.isnull().sum())
x=dataset.iloc[:,:-1]
y=dataset.iloc[:,-1]
x_train,x_test ,y_train,y_test=train_test_split(x,y,test_size=.20,random_state=30)
# for i in range(1,30):
#     knn = KNeighborsRegressor(n_neighbors=i)
#     knn.fit(x_train, y_train)
#     print(knn.score(x_train, y_train) * 100, knn.score(x_test, y_test) * 100,i)
knn=KNeighborsRegressor(n_neighbors=4)
knn.fit(x_train,y_train)
print(knn.score(x_train,y_train)*100 ,knn.score(x_test,y_test)*100)

#######################################
#####################################################|###### Practice another dataset
############################################
# import pandas as pd
# import matplotlib.pyplot as plt
# import seaborn as sns
# from sklearn.model_selection import train_test_split
# from sklearn.preprocessing import StandardScaler
# from sklearn.neighbors import  KNeighborsRegressor
#
# dataset=pd.read_csv("HeightVsWeight.csv")
# # print(dataset.head())
# # print(dataset.shape)
# print(dataset.info())
# x=dataset.iloc[:,:-1]
# y=dataset.iloc[:,-1]
#
#
# print(dataset.info())
# x_train,x_test ,y_train,y_test=train_test_split(x,y,test_size=.20,random_state=30)
# knn=KNeighborsRegressor(n_neighbors=4,p=1)
# knn.fit(x_train,y_train)
# print(knn.score(x_train,y_train)*100 ,knn.score(x_test,y_test)*100)
#

