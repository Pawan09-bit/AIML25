import pandas as pd
import matplotlib.pyplot as  plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression,Lasso,Ridge

from mlxtend.feature_selection import SequentialFeatureSelector
from sklearn.preprocessing import OrdinalEncoder

pd.set_option("display.max_columns",None)
pd.set_option("display.width",1000)
dataset =pd.read_csv("data.csv")
# print(dataset.shape)
# print(dataset.head())
# print(dataset.isnull().sum())
# print(dataset.describe())# for outliers, describe work only on numeric values
# sns.heatmap(data=dataset.corr(),annot=True)
# plt.show()
##standard scaling (this is process data cleaning part)

x= dataset.iloc[:,:-1]
y=dataset.iloc[:,-1]

sc =StandardScaler()
sc.fit(x)
x=pd.DataFrame(sc.transform(x),columns=x.columns)
# print(x)


x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=.20,random_state=42)
lr=LinearRegression()
lr.fit(x_train,y_train)
print(lr.score(x_train,y_train)*100, lr.score(x_test,y_test)*100)
# print(lr.coef_)#m
# print(lr.intercept_)#c

# plt.bar(x.columns,lr.coef_)
# pl.title("Linear Regression Coef values")
# plt.xlabel("Columns")
# plt.ylabel("Coef")
# plt.show()


#### LASSO regression
la = Lasso(alpha=0.1)
la.fit(x_train,y_train)
print(la.score(x_train,y_train)*100,la.score(x_test,y_test)*100)
# plt.bar(x.columns,la.coef_)
# pl.title("Lasso Regression Coef values")
# plt.xlabel("Columns")
# plt.ylabel("Coef")
# plt.show()

### Ridge regression
ri= Ridge()
ri.fit(x_train,y_train)
print(ri.score(x_train,y_train)*100,ri.score(x_test,y_test)*100)
# plt.bar(x.columns,la.coef_)
# pl.title("Lasso Regression Coef values")
# plt.xlabel("Columns")
# plt.ylabel("Coef")
# plt.show()

############################################################################################further exercise##################
# lr =LinearRegression()
# sf=SequentialFeatureSelector(lr,k_features=5,forward=False)
# sf.fit(x,y)
# print(sf.feature_names)
# print(sf.k_feature_names_)
# print(sf.k_score_)
#
#
# # Calculate bounds for numeric columns
# numeric_cols = dataset.select_dtypes(include=["int64", "float64"])
# q1 = numeric_cols.quantile(0.25)
# q3 = numeric_cols.quantile(0.75)
# iqr = q3 - q1
#
# lower_bound = q1 - 1.5 * iqr
# upper_bound = q3 + 1.5 * iqr
#
# # Keep only rows where all numeric values are within bounds
# mask = (numeric_cols >= lower_bound) & (numeric_cols <= upper_bound)
# filtered_dataset = dataset[mask.all(axis=1)]
#
# x=filtered_dataset.iloc[:,:-1]
# y=filtered_dataset.iloc[:,-1]
#
# sc =StandardScaler()
# sc.fit(x)
# x=pd.DataFrame(sc.transform(x),columns=x.columns)
# # print(x)
#
#
# x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=.20,random_state=42)
# lr=LinearRegression()
# lr.fit(x_train,y_train)
# print(lr.score(x_train,y_train)*100, lr.score(x_test,y_test)*100)
# #### LASSO regression
# la = Lasso(alpha=0.1)
# la.fit(x_train,y_train)
# print(la.score(x_train,y_train)*100,la.score(x_test,y_test)*100)
# ### Ridge regression
# ri= Ridge()
# ri.fit(x_train,y_train)
# print(ri.score(x_train,y_train)*100,ri.score(x_test,y_test)*100)




