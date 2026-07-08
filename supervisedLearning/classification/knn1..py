#KNN (Knn regression)
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
dataset=pd.read_csv("Social_Network_Ads.csv")
# print(dataset.head())
# print(dataset.info())
# print(dataset.shape)
sns.scatterplot(x="Age",y="EstimatedSalary",data=dataset,hue="Purchased")
# plt.show()
x=dataset.iloc[:,:-1]
y=dataset.iloc[:,-1]
st=StandardScaler()
st.fit(x)
x=pd.DataFrame(st.transform(x),columns=x.columns) # preprocessing mai ->fit_transform ,and using machine learning model that's time only-> fit
# print(x)
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=.2,random_state=42)

# for i in range(1,30):
#     knn1=KNeighborsClassifier(n_neighbors=i)
#     knn1.fit(x_train, y_train)
#     print(knn1.score(x_train, y_train) * 100, knn1.score(x_test, y_test) * 100,i)

kn=KNeighborsClassifier(n_neighbors=4,p=1)
kn.fit(x_train,y_train)
print(kn.score(x_train,y_train)*100 ,kn.score(x_test,y_test)*100)
print(kn.predict([[32,150000]])) #32,150000,1




################################################
################################################### Practice another Dataset
#####################################################
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler ,OrdinalEncoder
from sklearn.neighbors import KNeighborsClassifier

dataset=pd.read_csv("cancer_patient_data_sets.csv")
# print(dataset.head())
print(dataset.info())
# print(dataset.shape)
dataset.drop(columns=["Patient Id"],inplace=True)

oec= OrdinalEncoder(categories=[['Low', 'Medium', 'High']])
dataset["Level_New"] = oec.fit_transform(dataset[["Level"]])
dataset.drop(columns=["Level"], inplace=True)
print(dataset.info())

x=dataset.iloc[:,:-1]
y=dataset.iloc[:,-1]

st=StandardScaler()
st.fit(x)
x=pd.DataFrame(st.transform(x),columns=x.columns)
x_train ,x_test,y_train,y_test=train_test_split(x,y,test_size=.20,random_state=42)
kn=KNeighborsClassifier(n_neighbors=4,p=1)
kn.fit(x_train,y_train)
print(kn.score(x_train,y_train)*100,kn.score(x_test,y_test)*100)
