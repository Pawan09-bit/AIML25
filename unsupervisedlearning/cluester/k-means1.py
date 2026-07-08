##k-means use elbow method   dataset big ho to k-means
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
dataset=pd.read_csv("iris-k-means.csv")
# print(dataset.head())
# print(dataset.shape)
# sns.pairplot(data=dataset)
# plt.show()
wcss =[]
for i in range(2,21):
    km = KMeans(n_clusters=i, init="k-means++")
    km.fit(dataset)
    wcss.append(km.inertia_)
# print(wcss)
# print(len(wcss))
# plt.plot([i for i in range(2,21)],wcss,marker="o")
# # plt.xlabel("Numbers of Clusters ")
# # plt.xticks([i for i in range(2,21)])
# # plt.ylabel("WCCS")
# # plt.grid(axis="x")
# # plt.show()
#
kmc=KMeans(n_clusters=3)    #the print predict cluster by given input the 3 choose by "elbow" method
dataset["Predict"]=kmc.fit_predict(dataset)
# sns.pairplot(data=dataset,hue="Predict")
# plt.savefig("predict_iris.png")
# plt.show()

# org_dataset=pd.read_csv("iris.csv") #the print  cluster by using given original dataset
# sns.pairplot(data=org_dataset,hue="species")
# plt.savefig("original_iris.png")
# plt.show()
# print(kmc.labels_)
print(silhouette_score(dataset,kmc.labels_)) #0.6844657470953514
ss =[]  ###ss=silhouette_score
no_c = [j for j in range(2,21)]
for i in range(2,21):
    km = KMeans(n_clusters=i, init="k-means++")
    km.fit(dataset)
    ss.append(silhouette_score(dataset,km.labels_))
plt.plot(no_c,ss)
plt.xticks([i for i in range(2,21)])
plt.grid(axis="x")
plt.show()



















##################################################################
##################################################################Practice another dataset
###################################################################

# import pandas as pd
# import matplotlib.pyplot as plt
# import seaborn as sns
# from sklearn.cluster import KMeans
# pd.set_option("display.max_columns",None)
# pd.set_option("display.width",1000)
#
# dataset=pd.read_csv("penguins-1.csv")
# # print(dataset.head())
# # print(dataset.shape)
# # sns.pairplot(data=dataset)
# # plt.show()
# # print(dataset.isnull().sum())
# dataset['culmen_length_mm']=dataset['culmen_length_mm'].fillna(dataset['culmen_length_mm'].mean())
# dataset['culmen_depth_mm']=dataset['culmen_depth_mm'].fillna(dataset['culmen_depth_mm'].mean())
# dataset['flipper_length_mm']=dataset['flipper_length_mm'].fillna(dataset['flipper_length_mm'].mean())
# dataset['flipper_length_mm']=dataset['flipper_length_mm'].fillna(dataset['flipper_length_mm'].mean())
# dataset['body_mass_g']=dataset['body_mass_g'].fillna(dataset['body_mass_g'].mean())
# # print(dataset.isnull().sum())
# #
# wccs=[]
# for i in range(2,21):
#     km=KMeans(n_clusters=i,init="k-means++")
#     km.fit(dataset)
#     wccs.append(km.inertia_)
# # print(len(wccs))
# plt.plot([i for i in range(2,21)],wccs,marker="o")
# plt.xlabel("Number of clusters")
# plt.xticks([i for i in range(2,21)])
# plt.ylabel("WCCS")
# plt.grid(axis="x")
# plt.show()
# kmc=KMeans(n_clusters=3)
# dataset["Predict"]=kmc.fit_predict(dataset)
# sns.pairplot(data=dataset,hue="Predict")
# plt.savefig("predict_penguins.png")
# plt.show()
#
# org_dataset=pd.read_csv("penguins.csv")
# sns.pairplot(data=org_dataset,hue="sex")
# plt.savefig("original_penguins.png")
# plt.show()