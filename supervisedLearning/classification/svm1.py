###Support Vector Machine Classifier
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from mlxtend.plotting import plot_decision_regions
from sklearn.svm import SVC

dataset=pd.read_csv("placement_data_large.csv")
# print(dataset.head())
# print(dataset.shape)
# sns.scatterplot(x="CGPA",y="Score",data=dataset,hue="Placed")
# plt.show()
x=dataset.iloc[:,:-1]
y=dataset.iloc[:,-1]
x_train,x_test,y_train,y_test =train_test_split(x,y,test_size=.20,random_state=30)
svc1=SVC(kernel="linear") # 'linear','poly','sigmoid','rbf'
svc1.fit(x_train,y_train)
print(svc1.score(x_train,y_train)*100,svc1.score(x_test,y_test)*100)
plot_decision_regions(x.to_numpy(),y.to_numpy(),clf=svc1)
plt.show()

#######################################################
############################################################# Practice another dataset
##################################
# import pandas as pd
# import matplotlib.pyplot as plt
# import seaborn as sns
# from sklearn.preprocessing import StandardScaler
# from sklearn.model_selection import train_test_split
# from mlxtend.plotting import plot_decision_regions
# from sklearn.svm import SVC
# dataset=pd.read_csv("test.csv")
# # print(dataset.head())
# # print(dataset.shape)
# # sns.scatterplot(x="id",y="battery_power",data=dataset,hue="wifi")
# # plt.show()
# x=dataset.iloc[:,:-1]
# y=dataset.iloc[:,-1]
# st=StandardScaler()
# st.fit(x)
# x=pd.DataFrame(st.transform(x),columns=x.columns)
# x_train,x_test ,y_train ,y_test =train_test_split(x,y,test_size=.20,random_state=42)
# svc1=SVC( kernel="poly")
# svc1.fit(x_train,y_train)
# print(svc1.score(x_train,y_train)*100 ,svc1.score(x_test,y_test)*100)
