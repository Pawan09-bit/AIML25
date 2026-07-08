# ##############DBSCAN Clustering (non linear dataset)
# import pandas as pd
# import matplotlib.pyplot as plt
# import seaborn as sns
# from sklearn.datasets import make_moons
# from sklearn.cluster import DBSCAN
# pd.set_option("display.max_columns",1000)
# x,y=make_moons(n_samples=250 ,noise=.05) # n_samples=take n values form make_moons dataset,noise= (1)-Low noise (noise=0.01): Points stay close to their ideal moon shapes → easier to separate.- High noise (noise=0.3): Points scatter and overlap → harder to separate.
# # print(x)
# # print(y)
# df={"data1":x[:,0],"data2":x[:,1]}
# dataset=pd.DataFrame(df)
# # print(dataset)
# # sns.scatterplot(x="data1",y="data2",data=dataset) # check for linear separability use scatterplot
# # plt.show()
# db=DBSCAN(eps=.2,min_samples=4) #eps-> eps is radius ,& min_samples= minimum samples
# dataset["Predict"]=db.fit_predict(dataset)
# # print(dataset)
# sns.scatterplot(x="data1",y="data2",data=dataset,hue="Predict")
# plt.show()
####################
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import make_moons
from sklearn.cluster import DBSCAN
pd.set_option("display.max_columns",1000)
x,y=make_moons(n_samples=250,noise=.04)
df={"data1":x[:,0],"data2":x[:,1]}
dataset=pd.DataFrame(df)
print(dataset)
sns.scatterplot(x="data1",y="data2",data=dataset)
plt.show()
db=DBSCAN(eps=.2,min_samples=4)
dataset["Predict"]=db.fit_predict(dataset)
print(dataset)
sns.scatterplot(x="data1",y="data2",data=dataset,hue="Predict")
plt.show()