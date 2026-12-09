import pandas as pd
import sklearn
import matplotlib.pyplot as plt


df = pd.read_csv('http://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data', header=None)
df.columns = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width', 'species']


print(df)

print(df.head())
print(df.describe())    

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.scatter(df['sepal_length'], df['sepal_width'])
plt.xlabel('Sepal Length (cm)')
plt.ylabel('Sepal Width (cm)')
plt.title('Sepal Measurements')


plt.tight_layout()
plt.show()

x = df[['sepal_length', 'sepal_width', 'petal_length', 'petal_width']]
y = df['species']


from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)


from sklearn.linear_model import LogisticRegression
model = LogisticRegression(max_iter=200)
model.fit(x_train, y_train)

y_pred = model.predict(x_test)

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Classification Report:")
print(classification_report(y_test, y_pred))
print("Confusion Matrix:") 
print(confusion_matrix(y_test, y_pred))

new_sample = pd.DataFrame({'sepal_length' : [5.1], 'sepal_width': [3.5], 'petal_length': [1.4], 'petal_width': [0.2]})
new_prediction = model.predict(new_sample)

print("Predicted species for the new sample:", new_prediction[0])
