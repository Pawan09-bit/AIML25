import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB,BernoulliNB,MultinomialNB
from mlxtend.plotting import plot_decision_regions
dataset=pd.read_csv("placement_data_large.csv")
# print(dataset.head())
# print(dataset.shape)

x =dataset.iloc[:,:-1]
y =dataset.iloc[:,-1]
x_train ,x_test,y_train,y_test=train_test_split(x,y,test_size=.20,random_state=42)
# sns.kdeplot(data=dataset["Score"])
# plt.show()
# sns.kdeplot(data=dataset["CGPA"])
# plt.show()

gnb =GaussianNB()  # data is normal distribution
gnb.fit(x_train,y_train)
# print(gnb.score(x_train,y_train)*100 ,gnb.score(x_test,y_test)*100)

bn =BernoulliNB() # only input will be the form of binary(0,1)
bn.fit(x_train,y_train)
# print(bn.score(x_train,y_train)*100 ,bn.score(x_test,y_test)*100)

mn =MultinomialNB()  ### only input text data
mn.fit(x_train,y_train)
# print(mn.score(x_train,y_train)*100 ,mn.score(x_test,y_test)*100)

# plot_decision_regions(x.to_numpy(),y.to_numpy(),clf=gnb)
# plt.show()

# plot_decision_regions(x.to_numpy(),y.to_numpy(),clf=bn)
# plt.show()

plot_decision_regions(x.to_numpy(),y.to_numpy(),clf=mn)
plt.show()


##############################################
########################################################################## practice another dataset
################################################################
# import pandas as pd
# import matplotlib.pyplot as plt
# import seaborn as sns
# from sklearn.model_selection import train_test_split
# from mlxtend.plotting import  plot_decision_regions
# from sklearn.naive_bayes import GaussianNB,MultinomialNB,BernoulliNB
# from sklearn.preprocessing import OrdinalEncoder
# import numpy as np
#
#
#
# dataset = pd.read_csv("Social_Network_Ads.csv")
# # print(dataset.head())
# # print(dataset.shape)
#
#
#
# x=dataset.iloc[:,:-1]
# y=dataset.iloc[:,-1]
# x_train,x_test,y_train,y_test =train_test_split(x,y,test_size=.20,random_state=42)
# # sns.kdeplot(data=dataset["AGE"])
# # plt.show()
#
# # sns.kdeplot(data=dataset["EstimatedSalary"])
# # plt.show()
#
# gb=GaussianNB()
# gb.fit(x_train,y_train)
# print(gb.score(x_train,y_train)*100 ,gb.score(x_test,y_test)*100)
#
# mn=MultinomialNB()
# mn.fit(x_train,y_train)
# print(mn.score(x_train,y_train)*100 ,mn.score(x_test,y_test)*100)
#
# bn=BernoulliNB()
# bn.fit(x_train,y_train)
# print(bn.score(x_train,y_train)*100 ,bn.score(x_test ,y_test)*100)
#
# plot_decision_regions(x.to_numpy() ,y.to_numpy() ,clf=gb)
# plt.show()
# #
# plot_decision_regions(x.to_numpy(),y.to_numpy(),clf=mn)
# plt.show()
#
# plot_decision_regions(x.to_numpy(),y.to_numpy(),clf=bn)
# plt.show()
