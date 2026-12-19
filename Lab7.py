import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
sns.set_theme(style='whitegrid')
ad_data=pd.read_csv('advertising.csv')
print(ad_data.head().to_string(index=False))
ad_data.info()
print(ad_data.describe().to_string())

plt.figure(figsize=(7,4));sns.histplot(ad_data['Age'],bins=30);plt.title('Age distribution');plt.show()

sns.jointplot(data=ad_data,x='Age',y='Area Income',height=6);plt.show()

sns.jointplot(data=ad_data,x='Age',y='Daily Time Spent on Site',kind='kde',height=6);plt.show()

sns.jointplot(data=ad_data,x='Daily Time Spent on Site',y='Daily Internet Usage',height=6);plt.show()

nums=['Daily Time Spent on Site','Age','Area Income','Daily Internet Usage','Male','Clicked on Ad']
sns.pairplot(ad_data[nums],hue='Clicked on Ad',diag_kind='hist',height=1.5);plt.show()

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
features=['Daily Time Spent on Site','Age','Area Income','Daily Internet Usage','Male']
X=ad_data[features]; y=ad_data['Clicked on Ad']
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=.30,random_state=101,stratify=y)
model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000));model.fit(X_train,y_train)
print('Training rows:',len(X_train),'Test rows:',len(X_test))

from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
pred=model.predict(X_test);acc=accuracy_score(y_test,pred);cm=confusion_matrix(y_test,pred)
print(classification_report(y_test,pred));print('Confusion matrix:',cm);print(f'Accuracy: {acc:.4f}')
sns.heatmap(cm,annot=True,fmt='d',cmap='Blues');plt.xlabel('Predicted');plt.ylabel('Actual');plt.title('Confusion matrix');plt.show()