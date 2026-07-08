
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from werkzeug.debug.repr import missing
pd.set_option("display.max_columns",1000)
pd.set_option("display.max_rows",1000)
stores_dataset=pd.read_csv("stores.csv")
test_dataset=pd.read_csv("test.csv")
train_dataset=pd.read_csv("train.csv")
features_dataset=pd.read_csv("features.csv")
print("Stores dataset \n",stores_dataset.head())
print("test dataset \n",test_dataset.head())
print("train dataset \n",train_dataset.head())
print("features dataset \n",features_dataset.head())

x=pd.merge(stores_dataset ,pd.merge(train_dataset,features_dataset))
x_test=pd.merge(stores_dataset,pd.merge(test_dataset ,features_dataset))

# print(x.info())
total_cells_X=x.shape[0]*x.shape[1]
total_cells_Xtest=x_test.shape[0]*x_test.shape[1]

missing_values_x=x.isnull().sum()
missing_values_xtest=x_test.isnull().sum()

missing_values_percentage_x=(missing_values_x/x.shape[0])*100
missing_values_percentage_xtest=(missing_values_xtest/x_test.shape[0])*100

print("for x missing values",missing_values_percentage_x)
print("for xtest missing values",missing_values_percentage_xtest)

# Select only numeric columns
numeric_x = x.select_dtypes(include=['number', 'bool'])
# Compute correlation only on numeric data
f = plt.figure(figsize=(12,8))
plt.matshow(numeric_x.corr(), fignum=f.number)
plt.xticks(range(numeric_x.shape[1]), numeric_x.columns, fontsize=14, rotation=90)
plt.yticks(range(numeric_x.shape[1]), numeric_x.columns, fontsize=14)
cb = plt.colorbar()
cb.ax.tick_params(labelsize=14)
plt.title("Correlation Matrix", fontsize=16)
# plt.show()

x=x.drop(columns=['MarkDown1','MarkDown2','MarkDown3','MarkDown4','MarkDown5'])
x_test=x_test.drop(columns=['MarkDown1','MarkDown2','MarkDown3','MarkDown4','MarkDown5'])

print(x_test.Unemployment.filna(x_test.Unemployment.mean(),inplace=True))
print(x_test.CPI.filna(x_test.CPI.mean(),inplace=True))

type_mapping={'A':2,'B':1,'C':0}
x['Type']=x['Type'].map(type_mapping)
x_test['Type']=x_test['Type'].map(type_mapping)

x['IsHoliday']=x['IsHoliday'].astype(int)
x_test['IsHoliday']=x_test['IsHoliday'].astype(int)

# //Encode Date
def extract_year_and_month(dateString):
    year=dateString[:4]
    month=dateString[5:7]
    return  year ,month

year_values=[]
month_values=[]

for date in x.Date.values:
    year,month=extract_year_and_month(date)
    year_values.append(year)
    month_values.append(month)

x['Year']=year_values
x['Month']=month_values


year_values=[]
month_values=[]

for date in x_test.Date.values:
    year,month=extract_year_and_month(date)
    year_values.append(year)
    month_values.append(month)

x_test['Year']=year_values
x_test['Month']=month_values

