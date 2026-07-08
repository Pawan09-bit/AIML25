# #Support vector machine Regression
# import pandas as pd
# import matplotlib.pyplot as plt
# import  seaborn as sns
# from sklearn.model_selection import train_test_split
# from sklearn.svm import SVR
#
# dataset =pd.read_csv("placement.csv")
# # print(dataset.head())
# # sns.scatterplot(x="cgpa",y="package",data=dataset)
# # plt.show()
# x=dataset.iloc[:,:-1]
# y=dataset.iloc[:,-1]
# x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=.2,random_state=61)
# svr1=SVR(kernel="linear")
# svr1.fit(x_train,y_train)
# print(svr1.score(x_train,y_train)*100,svr1.score(x_test,y_test)*100)
# sns.scatterplot(x="cgpa",y="package",data=dataset)
# plt.scatter(dataset["cgpa"],svr1.predict(x),color="red")
# plt.show()


##################################################
##################################################################### Practice another dataset
###################################################
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler,OrdinalEncoder
from sklearn.model_selection import train_test_split
from mlxtend.plotting import plot_decision_regions
from sklearn.svm import SVR
pd.set_option("display.max_columns",None)
pd.set_option("display.width",1000)
dataset=pd.read_csv("possum.csv")
# print(dataset.head())
# print(dataset.shape)
print(dataset.isnull().sum())
# print(dataset.head())

oec=OrdinalEncoder(categories=[['m','f']])
dataset['New_sex']=oec.fit_transform(dataset[['sex']])

dataset["age"] = dataset["age"].fillna(dataset["age"].mode()[0])
dataset["footlgth"] = dataset["footlgth"].fillna(dataset["footlgth"].mode()[0])
print(dataset.isnull().sum())

dataset['New_belly']=dataset['belly']
print(dataset.drop(columns=["Pop","sex"],inplace=True))
x=dataset.iloc[:,:-1]
y=dataset.iloc[:,-1]
st=StandardScaler()
st.fit(x)
x= pd.DataFrame(st.transform(x),columns=x.columns)
x_train ,x_test ,y_train ,y_test =train_test_split(x,y,test_size=.20,random_state=42)
svr1=SVR(kernel="linear")
svr1.fit(x_train,y_train)
print(svr1.score(x_train,y_train)*100 ,svr1.score(x_test,y_test)*100)
