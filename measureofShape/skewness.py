## SKEWNESS
import pandas as pd
import matplotlib.pyplot as plt
import  seaborn as sns
import numpy as np
pd.set_option("display.max_columns",None)
pd.set_option("display.width",1000)
dataset=pd.read_csv("titanic.csv")
# print(dataset.shape)
# print(dataset.head())

# sns.histplot(x="Age",data=dataset)
# plt.show()
mean_age = np.mean(dataset["Age"])
mode_age = dataset["Age"].mode()[0]
median_age = np.median(dataset["Age"])
# print(mean_age,mode_age,median_age)
# print(dataset["Age"].isnull().sum())


data =np.random.normal(0,100,100)
# print(data)
df=pd.DataFrame({"x":data})
# print(df["x"].skew())
# print(dataset["Age"].skew())
print(df["x"].mean(),df["x"].mode(),df["x"].median())
sns.histplot(x="x",data=df)
plt.show()


