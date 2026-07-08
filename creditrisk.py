import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier ,plot_tree
from sklearn.svm import SVC
from sklearn.ensemble import VotingClassifier ,BaggingClassifier ,RandomForestClassifier
from sklearn.ensemble import GradientBoostingClassifier
from xgboost import  XGBClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from mlxtend.evaluate import accuracy_score
from sklearn.model_selection import RandomizedSearchCV


pd.set_option("display.max_columns",1000)
pd.set_option("display.max_rows",1000)
dataset=pd.read_csv("UCI_Credit_Card.csv")
# print(dataset.head())
# print(dataset.info())
# print(dataset.shape)
# print(dataset.isnull().sum())
# print(len(dataset[dataset.duplicated()]))

# print(dataset['EDUCATION'].unique())
# print(dataset['SEX'].unique())
# print(dataset['MARRIAGE'].unique())
# print(dataset['default.payment.next.month'].unique())


def remove_outliers_iqr(dataset,cols):
    # numeric_cols = dataset.select_dtypes(include=['float64', 'int64']).columns
    dataset_clean = dataset.copy()
    for col in cols:
        Q1 = dataset[col].quantile(0.25)
        Q3 = dataset[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        dataset_clean = dataset_clean[(dataset_clean[col] >= lower_bound) & (dataset_clean[col] <= upper_bound)]

    return dataset_clean
# Apply function
cols_to_clean = ['LIMIT_BAL','AGE','BILL_AMT1','BILL_AMT2','BILL_AMT3',
                 'BILL_AMT4','BILL_AMT5','BILL_AMT6',
                 'PAY_AMT1','PAY_AMT2','PAY_AMT3','PAY_AMT4','PAY_AMT5','PAY_AMT6']
new_dataset= remove_outliers_iqr(dataset,cols_to_clean)
print("Original shape:", dataset.shape)
print("After removing outliers:", new_dataset.shape)
print(dataset.head())

# sns.countplot(x='default.payment.next.month' ,data=new_dataset)
# plt.title("Default payment distribution")
# plt.show()
# sns.countplot(x='SEX',data=new_dataset)
# plt.title("Gender distribution")
# plt.show()
# sns.countplot(x='EDUCATION',data=new_dataset)
# plt.title("EDUCATION distribution")
# plt.show()
# sns.countplot(x='MARRIAGE',data=new_dataset)
# plt.title("MARRIAGE distribution")
# plt.show()
# sns.countplot(x='AGE',data=new_dataset)
# plt.title("AGE distribution")
# plt.show()
# sns.countplot(x='SEX', hue='default.payment.next.month', data=new_dataset)
# plt.title("SEX vs Default")
# plt.show()
# sns.countplot(x='MARRIAGE', hue='default.payment.next.month', data=new_dataset)
# plt.title("MARRIAGE vs Default")
# plt.show()
# sns.countplot(x='AGE', hue='default.payment.next.month', data=new_dataset)
# plt.title("AGE vs Default")
# plt.show()
# sns.countplot(x='EDUCATION', hue='default.payment.next.month', data=new_dataset)
# plt.title("EDUCATION vs Default")
# plt.show()

# sns.histplot(new_dataset['LIMIT_BAL'] ,kde=True)
# plt.title("Credit Limit Distribution")
# plt.show()
# sns.boxplot(x='default.payment.next.month', y='LIMIT_BAL', data=new_dataset)
# plt.show()

# pay_cols = ['PAY_0','PAY_2','PAY_3','PAY_4','PAY_5','PAY_6']
# for col in pay_cols:
#     sns.countplot(x=col, hue='default.payment.next.month', data=new_dataset)
#     plt.title(f"{col} vs Default")
#     plt.show()
#
# bill_cols = ['BILL_AMT1','BILL_AMT2','BILL_AMT3','BILL_AMT4','BILL_AMT5','BILL_AMT6']
# for col in bill_cols:
#     sns.countplot(x=col, hue='default.payment.next.month', data=new_dataset)
#     plt.title(f"{col} vs Default")
#     plt.show()

# plt.figure(figsize=(18,12))
# sns.heatmap(new_dataset.corr(), cmap='coolwarm', annot=False)
# plt.title("Correlation Heatmap")
# plt.show()
#
# sns.pairplot(new_dataset[['LIMIT_BAL','AGE','default.payment.next.month']])
# plt.show()
# print(new_dataset['default.payment.next.month'].value_counts())
# sns.countplot(x='default.payment.next.month',data=new_dataset)
# plt.title("Default Payment Distribution After Outlier Removal")
# plt.show()


new_dataset = pd.get_dummies(new_dataset, columns=['EDUCATION','MARRIAGE'])
# new_dataset.drop(['EDUCATION_Others', 'MARRIAGE_Others'], axis=1, inplace=True)
new_dataset = pd.get_dummies(new_dataset, columns=['PAY_0', 'PAY_2', 'PAY_3', 'PAY_4', 'PAY_5', 'PAY_6'], drop_first = True )

x=new_dataset.drop('default.payment.next.month',axis=1)
y=new_dataset['default.payment.next.month'].astype(int).values
scaler=StandardScaler()
X=scaler.fit_transform(x)
x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2,random_state=42, stratify=y)
#
lr=LogisticRegression(class_weight='balanced', max_iter=1000)
lr.fit(x_train,y_train)
print("Logistic Regression:",lr.score(x_test ,y_test)*100 ,lr.score(x_train ,y_train)*100)
y_pre_lr=lr.predict(x_test)
score_lr= round(accuracy_score(y_pre_lr ,y_test)*100,1)
print("The accuracy score achieved using LogisticRegression is: ",score_lr,"%")
#
# gb=GaussianNB()
# gb.fit(x_train ,y_train)
# print(gb.score(x_test,y_test)*100 ,gb.score(x_train,y_train)*100)
# y_pre_gb=gb.predict(x_test)
# score_gb = round(accuracy_score(y_pre_gb ,y_test)*100,1)
# print("The accuracy score achieved using NaiveByes GaussianNB is: ",score_gb,"%")
#
dtc=DecisionTreeClassifier()
dtc.fit(x_train ,y_train)
print(dtc.score(x_test,y_test)*100 ,dtc.score(x_train,y_train)*100)
y_pre_dtc=dtc.predict(x_test)
score_dtc = round(accuracy_score(y_pre_dtc ,y_test)*100,1)
print("The accuracy score achieved using DecisionTreeClassifier is: ",score_dtc,"%")
#
# svc1=SVC()
# svc1.fit(x_train ,y_train)
# print(svc1.score(x_test,y_test)*100 ,svc1.score(x_train,y_train)*100)
# y_pre_svc1=svc1.predict(x_test)
# score_svc1 = round(accuracy_score(y_pre_svc1 ,y_test)*100,1)
# print("The accuracy score achieved using SVC is: ",score_svc1,"%")
#
#
# li=[("dt1",DecisionTreeClassifier()),("sv1",SVC()),("gb",GaussianNB())]
# vc=VotingClassifier(li,weights=[8,10,6])
# vc.fit(x_train,y_train)
# print("Voting classifier:",vc.score(x_train,y_train)*100,vc.score(x_test,y_test)*100)
#
# bc=BaggingClassifier()
# bc.fit(x_train ,y_train)
# print(bc.score(x_test,y_test)*100 ,bc.score(x_train,y_train)*100)
# y_pre_bc=bc.predict(x_test)
# score_bc= round(accuracy_score(y_pre_bc ,y_test)*100,1)
# print("The accuracy score achieved using BaggingClassifier is: ",score_bc,"%")
#
# st=StandardScaler()
# x_train = st.fit_transform(x_train)
# x_test = st.transform(x_test)
# st.fit(x)
# x = pd.DataFrame(st.transform(x), columns=x.columns)
# x=pd.DataFrame(st.transform(x),columns=x.columns)
# kn=KNeighborsClassifier(n_neighbors=4,p=1)
# kn.fit(x_train,y_train)
# print(kn.score(x_train,y_train)*100 ,kn.score(x_test,y_test)*100)
# y_pre_kn=kn.predict(x_test)
# score_kn= round(accuracy_score(y_pre_kn ,y_test)*100,1)
# print("The accuracy score achieved using KNeighborsClassifier is: ",score_kn,"%")
#
# rf=RandomForestClassifier()
# rf.fit(x_train ,y_train)
# print(rf.score(x_test,y_test)*100 ,rf.score(x_train,y_train)*100)
# y_pre_rf=rf.predict(x_test)
# score_rf= round(accuracy_score(y_pre_rf ,y_test)*100,1)
# print("The accuracy score achieved using RandomForestClassifier is: ",score_rf,"%")
#
# gbc=GradientBoostingClassifier()
# gbc.fit(x_train ,y_train)
# print(gbc.score(x_test,y_test)*100 ,gbc.score(x_train,y_train)*100)
# y_pre_gbc=gbc.predict(x_test)
# score_gbc= round(accuracy_score(y_pre_gbc ,y_test)*100,1)
# print("The accuracy score achieved using GradientBoostingClassifier is: ",score_gbc,"%")
#
# xgb=XGBClassifier()
# xgb.fit(x_train ,y_train)
# print(xgb.score(x_test,y_test)*100 ,xgb.score(x_train,y_train)*100)
# y_pre_xgb=xgb.predict(x_test)
# score_xgb= round(accuracy_score(y_pre_xgb ,y_test)*100,1)
# print("The accuracy score achieved using GradientBoostingClassifier is: ",score_xgb,"%")



######################################GRID
penalties = ['l1','l2', 'elasticnet', 'none']
c=[0.0001, 0.001, 0.1, 0.5, 0.75, 1, 1.25, 1.5, 5, 10]
param_dict = {'penalty':penalties,
              'max_iter' : [100, 1000,2500, 5000],
              'C' : c }
logi =LogisticRegression()
logi_grid =GridSearchCV(estimator=logi ,param_grid=param_dict ,cv = 5, verbose=3, n_jobs = -1, scoring='roc_auc')
logi_grid.fit(x_train,y_train)
print("LogisticRegression grid",logi_grid.score(x_test,y_test)*100 ,logi_grid.score(x_train,y_train)*100)
y_pre_logi_grid=logi_grid.predict(x_test)
score_logi_grid= round(accuracy_score(y_pre_logi_grid ,y_test)*100,1)
print("The accuracy score achieved using Logistic Classifier Grid is: ",score_logi_grid,"%")

depth_of_tree=[20,25,30,35]
min_samples_split =[0.001 ,0.01 ,0.05]
min_samples_leaf =[40 ,50,60]
param_dict={'max_depth':depth_of_tree,
            'min_samples_split':min_samples_split,
            'min_samples_leaf':min_samples_leaf}
dtc=DecisionTreeClassifier()
dtc_grid=GridSearchCV( estimator=dtc,param_grid = param_dict,
                       cv = 5, verbose=3, n_jobs = -1, scoring='roc_auc')
dtc_grid.fit(x_train,y_train)
print("DecisionTreeClassifier grid",dtc_grid.score(x_train,y_train)*100,dtc_grid.score(x_test,y_test)*100)
y_pre_dtc_grid=dtc_grid.predict(x_test)
score_dtc_grid= round(accuracy_score(y_pre_dtc_grid ,y_test)*100,1)
print("The accuracy score achieved using DecisionTreeClassifier Grid is: ",score_dtc_grid,"%")


# #########################################support vector machine
param_dict ={'C':[1,10] ,'kernel':['rbf']}
svm=SVC(probability=True)
svm_grid =RandomizedSearchCV(estimator=svm ,param_distributions=param_dict,cv=2 ,verbose=2 ,n_jobs=-1,scoring='roc_auc')
svm_grid.fit(x_train ,y_train)
print("support vector machines", svm_grid.score(x_train ,y_train) * 100, svm_grid.score(x_test,y_test) * 100)
y_pre_svm_grid=svm_grid.predict(x_test)
score_svm_grid= round(accuracy_score(y_pre_svm_grid ,y_test)*100,1)
print("The accuracy score achieved using support vector machines Grid is: ",score_svm_grid,"%")


# #############################Random Forest Classifer
n_estimators = [100,150,200]
max_depth = [10,20,30]
min_samples_split = [50,100,150]
min_samples_leaf = [40,50]
param_dict = {'n_estimators' : n_estimators,
              'max_depth' : max_depth,
              'min_samples_split' : min_samples_split,
              'min_samples_leaf' : min_samples_leaf}

rfc = RandomForestClassifier()
rfc_grid = GridSearchCV(estimator=rfc,
                       param_grid = param_dict,
                       cv = 5, verbose=2, scoring='roc_auc')
rfc_grid.fit(x_train ,y_train)
print("support vector machines", rfc_grid.score(x_train ,y_train) * 100, rfc_grid.score(x_test,y_test) * 100)
y_pre_rfc_grid=rfc_grid.predict(x_test)
score_rfc_grid= round(accuracy_score(y_pre_rfc_grid ,y_test)*100,1)
print("The accuracy score achieved using RandomForestClassifier Grid is: ",score_rfc_grid,"%")


learning_rates = [1, 0.5, 0.25, 0.1, 0.05, 0.01]
n_estimators = [100,150,200]
max_depth = [10,20,30]
min_samples_split = [50,100,150]
min_samples_leaf = [40,50]
param_dict = {'learning_rate': learning_rates,
              'n_estimators' : n_estimators,
              'max_depth' : max_depth,
              'min_samples_split' : min_samples_split,
              'min_samples_leaf' : min_samples_leaf}
gbc=GradientBoostingClassifier()
gbc_grid = RandomizedSearchCV(estimator=gbc,
                       param_distributions = param_dict,
                       cv = 2, verbose=2, scoring='roc_auc')
gbc_grid.fit(x_train,y_train)
print("support vector machines", gbc_grid.score(x_train ,y_train) * 100, gbc_grid.score(x_test,y_test) * 100)
y_pre_gbc_grid=gbc_grid.predict(x_test)
score_gbc_grid= round(accuracy_score(y_pre_gbc_grid ,y_test)*100,1)
print("The accuracy score achieved using GradientBoostingClassifier Grid is: ",score_gbc_grid,"%")

########################XG BOOSTING
param_dict = {'learning_rate': [0.15, 0.1, 0.05],
              'n_estimators' : [200, 250],
              'max_depth' : [15,20,25],
              'min_child_weight' : [1,3],
              'gamma': [0.3, 0.2, 0.1],
              'min_samples_leaf' : [40, 50]}
xgb = XGBClassifier()
xgb_grid = RandomizedSearchCV(estimator=xgb,
                       param_distributions = param_dict,
                       n_jobs=-1, n_iter=5, cv = 3,
                       verbose=2, scoring='roc_auc')
xgb_grid.fit(x_train,y_train)
print("support vector machines", xgb_grid.score(x_train ,y_train) * 100, xgb_grid.score(x_test,y_test) * 100)
y_pre_xgb_grid=xgb_grid.predict(x_test)
score_xgb_grid= round(accuracy_score(y_pre_xgb_grid ,y_test)*100,1)
print("The accuracy score achieved using XGBClassifier   Grid is: ",score_xgb_grid,"%")




