## cross validation in machine learning
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import  LeavePOut ,LeaveOneOut ,KFold ,StratifiedKFold ,cross_val_score
from sklearn.linear_model import LinearRegression
dataset=pd.read_csv("placement.csv")
# print(dataset.shape)
# print(dataset.info())
# print(dataset.isnull().sum())
new_dataset=dataset.head(10)
# x=new_dataset[["cgpa"]]
x=new_dataset.iloc[:,:-1]
y=new_dataset["package"]
# y=new_dataset.iloc[:,-1]
# lr=LinearRegression()

# lo=LeaveOneOut()
# for train ,test in lo.split(x, y):
#     print(train, test)

# lp=LeavePOut(p=2) ########p=2 [0 1] ,[0 2] [0,3]
# for train ,test in lp.split(x, y):
#     print(train, test)

# kf=KFold(n_splits=5)
# for train ,test in kf.split(x, y):
#     print(train, test)
#

################ skf=StratifiedKFold(n_splits=5)# the use only classification data , not use for regression dataset
################ for train, test in skf.split(x, y):
#                          print(train, test)
# x=dataset[["cgpa"]]
# y=dataset["package"]
# lr=cross_val_score(LinearRegression(),x,y,cv=5)*100
# print(np.sort(lr))

# lr=cross_val_score(LinearRegression(),x,y,cv=KFold(n_splits=5))*100
# print(np.sort(lr))

lr=cross_val_score(LinearRegression(),x,y,cv=LeavePOut(p=2))*100  ## ## is cv mai model name write karte hai
print(np.sort(lr))





# ###################################################
# ####################################################### Practice another dataset
# ################################################
# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# import seaborn as sns
# from sklearn.model_selection import LeavePOut ,LeaveOneOut,KFold,StratifiedKFold ,cross_val_score
# from sklearn.linear_model import LinearRegression
# dataset=pd.read_csv("HeightVsWeight.csv")
# # print(dataset.head())
# # print(dataset.shape)
# # print(dataset.isnull().sum())
# x=dataset.iloc[:,:-1]
# y=dataset.iloc[:,-1]
# # lr=LinearRegression()
#
# # lp=LeavePOut(p=2) #########p=2 [0 1] ,[0 2] [0,3]
# # for train ,test in lp.split(x,y):
# #     print(train ,test)
#
# # lo=LeaveOneOut()   ############ [0],[1],[2] ,[3]
# # for train,test in lo.split(x,y):
# #     print(train ,test)
#
# # kf=KFold(n_splits=5)
# # for train ,test in kf.split(x,y):
# #     print(train ,test)
#
#
# ######################## skf=StratifiedKFold(n_splits=5)  ##the use only classification data , not use for regression dataset
# ######################## for train,test in skf.split(x,y):
# ########################     print(train ,test)
#
# # lr=cross_val_score(LinearRegression(),x,y,cv=5)*100
# # print(np.sort(lr))
#
# # lr=cross_val_score(LinearRegression(),x,y,cv=KFold(n_splits=5))*100
# # print(np.sort(lr))
# #
# # lr=cross_val_score(LinearRegression(),x,y,cv=LeavePOut(p=2))*100  ## ## is cv mai model name write karte hai
# # print(np.sort(lr))
