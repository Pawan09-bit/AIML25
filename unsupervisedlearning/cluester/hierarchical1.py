# ###Hierarchical Clustering  ,dataset small ho to Hierarchical
# import pandas as pd
# import matplotlib.pyplot as plt
# import seaborn as sns
# import scipy.cluster.hierarchy as sc
# from sklearn.cluster import AgglomerativeClustering
# dataset=pd.read_csv("iris-k-means.csv")
# # print(dataset.head())
# # print(dataset.shape)
# # sns.pairplot(data=dataset)
# # plt.show()
# plt.figure(figsize=(20,20))
# sc.dendrogram(sc.linkage(dataset,method="single",metric="euclidean"))
# plt.savefig("iris_dendrogram.png")
# plt.show()
#
# ac=AgglomerativeClustering(n_clusters=2,linkage="single")  # find cluster=2 by using long-vertical line cut by horizontal line
# dataset["Predict"]=ac.fit_predict(dataset)
# # print(dataset.head())
# sns.pairplot(data=dataset,hue="Predict")
# plt.show()
#

# #####################################################################
# ##############################################Practice another dataset
# ########################################################
# import pandas as pd
# import seaborn as sns
# import matplotlib.pyplot as plt
# import scipy.cluster.hierarchy as sc
# from sklearn.cluster import AgglomerativeClustering
# from sklearn.metrics import silhouette_score
# dataset=pd.read_csv("Country-data-1.csv")
# # print(dataset.head())
# # print(dataset.shape)
# # sns.pairplot(data=dataset)
# # plt.show()
# plt.figure(figsize=(20,20))
# sc.dendrogram(sc.linkage(dataset,method="single",metric="euclidean"))
# plt.savefig("country-dataset-dendrogram.png")
# plt.show()
# ac=AgglomerativeClustering(n_clusters=2,linkage="single")
# dataset["Predict"]=ac.fit_predict(dataset)
# # print(dataset.head())
# sns.pairplot(data=dataset ,hue="Predict")
# plt.savefig("predict_country.png")
# # plt.show()
#
# org_dataset=pd.read_csv("Country-data.csv")
# sns.pairplot(data=org_dataset,hue="country")
# plt.savefig("original_country.png")
# plt.show()

###silhouette_score
# print(silhouette_score(dataset,ac.labels_))
# ss =[]  ###ss=silhouette_score
# no_c = [j for j in range(2,21)]
# for i in range(2,21):
#     ag = AgglomerativeClustering(n_clusters=i, linkage="single")
#     ag.fit(dataset)
#     ss.append(silhouette_score(dataset,ag.labels_))
# plt.plot(no_c,ss)
# plt.xticks([i for i in range(2,21)])
# plt.grid(axis="x")
# plt.show()

