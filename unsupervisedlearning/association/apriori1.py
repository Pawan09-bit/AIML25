### Association rule apriori algorithm
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import collections
from mlxtend.preprocessing.transactionencoder import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules ,fpgrowth
pd.set_option("display.max_rows",1000)
pd.set_option("display.max_columns",1000)
pd.set_option("display.width",None)
dataset=pd.read_csv("groceries.csv")
# print(dataset.head())
# print(dataset.shape)
# print(dataset.info())
# print(dataset.isnull().sum())
# print(type(dataset["Item 2"][0]))
# print(type(dataset["Item 6"][0])) # check null value type =<class 'float'>
# print(dataset.shape[0])
cust_per_item =[]
for i in range(0,dataset.shape[0]):
    cust =[]
    for j in dataset.columns:
        if type(dataset[j][i]) == str:
            cust.append(dataset[j][i])
    cust_per_item.append(cust)
# print(cust_per_item)
# data =["a","a","a","b","b","c","c","d","e"]
# print(collections.Counter(data))
data =[]
for i in cust_per_item:
    for j in i:
        data.append(j)
# print(data)
# print(collections.Counter(data))
p_items =collections.Counter(data)
p_dict=({"Item Name":p_items.keys(),"Values":p_items.values()})
# print(pd.DataFrame(p_dict).sort_values(by=["Values"],ascending=False))
tr=TransactionEncoder()
tr.fit(cust_per_item)
df=pd.DataFrame(tr.transform(cust_per_item),columns=tr.columns_)
# print(df)
# print(apriori(df,min_support=.05,use_colnames=True,max_len=3))
print(fpgrowth(df,min_support=.05,use_colnames=True,max_len=3).sort_values(by=["support"],ascending=False))


