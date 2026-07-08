#########practice dataset-1
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import OrdinalEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
import numpy as np
pd.set_option("display.max_columns",None)
pd.set_option("display.max_rows",None)
pd.set_option("display.width",1000)
dataset=pd.read_csv("housing.csv")
# print(dataset.head())
# print(dataset.info())
# print(dataset.shape)
# print(dataset.select_dtypes("object"))
# print(dataset["ocean_proximity"].unique())
# print(dataset.isnull().sum())
dataset["total_bedrooms"]=dataset["total_bedrooms"].fillna(dataset["total_bedrooms"].mean())
print(dataset.isnull().sum())
oec = OrdinalEncoder(categories=[['NEAR BAY', '<1H OCEAN', 'INLAND', 'NEAR OCEAN' ,'ISLAND']])
dataset['New_ocean_proximity']=oec.fit_transform(dataset[["ocean_proximity"]])
# print(dataset.head())
dataset.drop("ocean_proximity",axis=1,inplace=True)
# print(dataset.head(30))
# sns.histplot(data=dataset, x="median_house_value", bins=50, color="blue", edgecolor="black")
# plt.title("Distribution of Median House Value")
# plt.xlabel("Median House Value")
# plt.ylabel("Frequency")
# plt.tight_layout()
# plt.show()

#outliers detection &handling
# sns.boxplot(x=dataset["total_rooms"],data = dataset)
# plt.title("Boxplot of total_rooms")
# plt.show()

q1=dataset["total_rooms"].quantile(0.25)
q3=dataset["total_rooms"].quantile(0.75)
print(q1,q3)
iqr=q3-q1
lower_bound=q1-(1.5*iqr)
upper_bound=q3+(1.5*iqr)
new_dataset=dataset[(dataset["total_rooms"]>=lower_bound)&(dataset["total_rooms"]<=upper_bound)]
print(dataset.shape)
print("using iqr",new_dataset.shape)
# sns.boxplot(x=new_dataset["total_rooms"],data =new_dataset)
# plt.title(" After removing outliers Boxplot of total_rooms")
# plt.show()

##################2
# sns.boxplot(x=dataset["total_bedrooms"],data = dataset)
# plt.title("Boxplot of total_bedrooms")
# plt.show()
q1=dataset["total_bedrooms"].quantile(0.25)
q3=dataset["total_bedrooms"].quantile(0.75)
print(q1,q3)
iqr=q3-q1
lower_bound=q1-(1.5*iqr)
upper_bound=q3+(1.5*iqr)
new_dataset=dataset[(dataset["total_bedrooms"]>=lower_bound)&(dataset["total_bedrooms"]<=upper_bound)]
print(dataset.shape)
print("using iqr",new_dataset.shape)
# sns.boxplot(x=new_dataset["total_bedrooms"],data =new_dataset)
# plt.title(" After removing outliers Boxplot of total_bedrooms")
# plt.show()

#######################3
# sns.boxplot(x=dataset["population"],data = dataset)
# plt.title("Boxplot of population")
# plt.show()
q1=dataset["population"].quantile(0.25)
q3=dataset["population"].quantile(0.75)
print(q1,q3)
iqr=q3-q1
lower_bound=q1-(1.5*iqr)
upper_bound=q3+(1.5*iqr)
new_dataset=dataset[(dataset["population"]>=lower_bound)&(dataset["population"]<=upper_bound)]
print(dataset.shape)
print("using iqr",new_dataset.shape)
# sns.boxplot(x=new_dataset["population"],data =new_dataset)
# plt.title(" After removing outliers Boxplot of population")
# plt.show()
#####################4
# sns.boxplot(x=dataset["households"],data = dataset)
# plt.title("Boxplot of households")
# plt.show()
q1=dataset["households"].quantile(0.25)
q3=dataset["households"].quantile(0.75)
print(q1,q3)
iqr=q3-q1
lower_bound=q1-(1.5*iqr)
upper_bound=q3+(1.5*iqr)
new_dataset=dataset[(dataset["households"]>=lower_bound)&(dataset["households"]<=upper_bound)]
print(dataset.shape)
print("using iqr",new_dataset.shape)
# sns.boxplot(x=new_dataset["households"],data =new_dataset)
# plt.title(" After removing outliers Boxplot of households")
# plt.show()
#######################5
# sns.boxplot(x=dataset["median_income"],data = dataset)
# plt.title("Boxplot of median_income")
# plt.show()
q1=dataset["median_income"].quantile(0.25)
q3=dataset["median_income"].quantile(0.75)
print(q1,q3)
iqr=q3-q1
lower_bound=q1-(1.5*iqr)
upper_bound=q3+(1.5*iqr)
new_dataset=dataset[(dataset["median_income"]>=lower_bound)&(dataset["median_income"]<=upper_bound)]
print(dataset.shape)
print("using iqr",new_dataset.shape)
# sns.boxplot(x=new_dataset["median_income"],data =new_dataset)
# plt.title(" After removing outliers Boxplot of median_income")
# plt.show()
#########################6
# sns.boxplot(x=dataset["median_house_value"],data = dataset)
# plt.title("Boxplot of median_house_value")
# plt.show()
q1=dataset["median_house_value"].quantile(0.25)
q3=dataset["median_house_value"].quantile(0.75)
print(q1,q3)
iqr=q3-q1
lower_bound=q1-(1.5*iqr)
upper_bound=q3+(1.5*iqr)
new_dataset=dataset[(dataset["median_house_value"]>=lower_bound)&(dataset["median_house_value"]<=upper_bound)]
print(dataset.shape)
print("using iqr",new_dataset.shape)
# sns.boxplot(x=new_dataset["median_house_value"],data =new_dataset)
# plt.title(" After removing outliers Boxplot of median_house_value")
# plt.show()
#########################7
# sns.boxplot(x=dataset["New_ocean_proximity"],data = dataset)
# plt.title("Boxplot of ocean_proximity")
# plt.show()
q1=dataset["New_ocean_proximity"].quantile(0.25)
q3=dataset["New_ocean_proximity"].quantile(0.75)
print(q1,q3)
iqr=q3-q1
lower_bound=q1-(1.5*iqr)
upper_bound=q3+(1.5*iqr)
new_dataset=dataset[(dataset["New_ocean_proximity"]>=lower_bound)&(dataset["New_ocean_proximity"]<=upper_bound)]
print(dataset.shape)
print("using iqr",new_dataset.shape)
# sns.boxplot(x=new_dataset["New_ocean_proximity"],data =new_dataset)
# plt.title(" After removing outliers Boxplot ofNew_ocean_proximity")
# plt.show()
############
dataset=new_dataset.reset_index(drop=True)
dataset["rooms_per_household"] = dataset["total_rooms"] / dataset["households"]
dataset["bedrooms_per_room"] = dataset["total_bedrooms"] / dataset["total_rooms"]
dataset["population_per_household"] = dataset["population"] / dataset["households"]
x=dataset.drop("median_house_value",axis=1)
y=dataset["median_house_value"]
y_log=np.log1p(y)
x_train,x_test,y_train,y_test=train_test_split(x,y_log,test_size=.20,random_state=42)
scaler=StandardScaler()
x_train_scaled=scaler.fit_transform(x_train)
x_test_scaled=scaler.transform(x_test)

gb=GradientBoostingRegressor(n_estimators=300,learning_rate=0.05,max_depth=5,subsample=0.8,random_state=42)
gb.fit(x_train_scaled,y_train) ############the best score
print(gb.score(x_train_scaled,y_train)*100,gb.score(x_test_scaled,y_test)*100)

rfc=RandomForestRegressor(n_estimators=300,max_depth=20,max_features='sqrt',min_samples_leaf=2,random_state=42)
rfc.fit(x_train_scaled,y_train)
print(rfc.score(x_train_scaled,y_train)*100,rfc.score(x_test_scaled,y_test)*100)