
# import pandas as pd
# import  matplotlib.pyplot as plt
# import seaborn as sns
# from sklearn.preprocessing import OneHotEncoder
# from sklearn.model_selection import train_test_split
# from sklearn.linear_model import LinearRegression
#
# pd.set_option("display.max_columns",1000)
# pd.set_option("display.max_rows",1000)
# pd.set_option("display.width",None)
# dataset=pd.read_csv("sleep.csv")
# print(dataset.head(10))
# print(dataset.shape)
# print(dataset.info())
# print(dataset.isnull().sum())
# # sns.boxplot(x="body_weight",data=dataset)#body_weight,brain_weight
# # plt.show()
# # sns.histplot(x="body_weight",data=dataset)
# # plt.show()
# ohe=OneHotEncoder()
# ohe.fit(dataset)
# ohe.transform(dataset)
# dataset = ohe.fit_transform(dataset)
# # q1=dataset["body_weight"].quantile(0.25)
# # q3=dataset["body_weight"].quantile(0.75)
# # iqr=q3-q1
# # lower_bound=q1-(iqr*1.5)
# # upper_bound=q3+(iqr*1.5)
# # dataset=dataset[(dataset["body_weight"]>=lower_bound)&(dataset["body_weight"]<=upper_bound)]
#
# # q1=dataset["brain_weight"].quantile(0.25)
# # q3=dataset["brain_weight"].quantile(0.75)
# # iqr=q3-q1
# # lower_bound=q1-(iqr*1.5)
# # upper_bound=q3+(iqr*1.5)
# # dataset=dataset[(dataset["brain_weight"]>=lower_bound)&(dataset["brain_weight"]<=upper_bound)]
# # dataset.drop_duplicates(inplace=True)
#
# x=dataset.iloc[:,:-1]
# y=dataset.iloc[:,-1]
# x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=.20,random_state=42)
# lr=LinearRegression()
# lr.fit(x_train,y_train)
# print("Linear Regression:",lr.score(x_train,y_train)*100,lr.score(x_test,y_test)*100)
# Project: Women Safety Backend (Modular Python)
# Files included in this single code document. Each file is separated by a header comment.
# Save each section into the filename shown and follow the README at the end to run.

