import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE




credit = pd.read_csv('https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv')
##print(credit.head(10))
print(credit['Class'].value_counts())

# Özellikler ve hedef sütunları ayır
X = credit.drop(columns=["Amount"])  # Tüm diğer sütunları al
y = credit["Amount"]  # Tahmin etmek istediğimiz sütun

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model=LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
 #Use regression metrics
print('Linear Regression:')
print(f'Mean Squared Error: {mean_squared_error(y_test, y_pred):.2f}')
print(f'R² Score: {r2_score(y_test, y_pred):.2f}')

X2=credit.drop(columns=["Class"])  # Tüm diğer sütunları al
y2=credit['Class']
X_train, X_test, y_train, y_test = train_test_split(X2, y2, test_size=0.2, random_state=42)
model2=LogisticRegression(max_iter=10000)
model2.fit(X_train, y_train)
y_pred2 = model2.predict(X_test)
print('Logistic Regression:')
print(accuracy_score(y_test, y_pred2))

# --- SMOTE uygulama ---
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)
model2.fit(X_train_smote, y_train_smote)
y_pred2 = model2.predict(X_test)
print('Logistic Regression with SMOTE:')
print(accuracy_score(y_test, y_pred2))
