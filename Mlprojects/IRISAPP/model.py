import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
df = pd.read_csv('iris.csv')
# Select columns by index: columns 2 to 5 (index 1 to 4)
x = df.iloc[:,1:5]
y = df.iloc[:,5]
# split data
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.1,random_state=15 )
# create model
knn=KNeighborsClassifier(n_neighbors=7)
knn.fit(x_train,y_train)

# create pickle dump
pickle.dump(knn,open("model.pkl","wb"))