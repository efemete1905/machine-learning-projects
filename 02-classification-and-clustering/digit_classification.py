from matplotlib import pyplot as plt
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, accuracy_score
from sklearn.model_selection import train_test_split, cross_val_score, LeaveOneOut
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
import seaborn as sns
from sklearn.svm import SVC

digits = load_digits()
digits_X = digits['data']
digits_y = digits['target']
X_train, X_test, y_train, y_test = train_test_split(digits_X, digits_y, test_size=0.2, random_state=42)
model=LogisticRegression(max_iter=10000)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
cm=confusion_matrix(y_test, y_pred)
print(cm)
print('Holdout score for Logistic Regression:')
print(accuracy_score(y_test, y_pred))
ConfusionMatrixDisplay.from_predictions(y_test, y_pred)

model2=KNeighborsClassifier(n_neighbors=3)
model2.fit(X_train, y_train)
y_pred2 = model2.predict(X_test)
# 3. Doğruluk oranını hesapla
print('Holdout score for KNN:')
print(accuracy_score(y_test, y_pred2))
ConfusionMatrixDisplay.from_predictions(y_test, y_pred2)



# PCA ile 2 boyuta indir
pca = PCA(n_components=2)
X_pca = pca.fit_transform(digits_X)
plt.figure(figsize=(10, 6))
sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=digits_y, palette="tab10", alpha=0.7, edgecolor="k")
plt.xlabel("1. Ana Bileşen")
plt.ylabel("2. Ana Bileşen")
plt.title("PCA ile Görselleştirme")

model3 = SVC(kernel='rbf', gamma='scale', C=1.0)
model3.fit(X_train, y_train)
y_pred3 = model3.predict(X_test)
print('Holdout score for SVC:')
print(accuracy_score(y_test, y_pred3))
ConfusionMatrixDisplay.from_predictions(y_test, y_pred3)

plt.show()

# Cross-validation scores

scores=cross_val_score(model,digits_X,digits_y,cv=5)
print('Cross-validation score for Logistic Regression:')
print(scores.mean())

scores=cross_val_score(model2,digits_X,digits_y,cv=5)
print('Cross-validation score for KNN:')
print(scores.mean())

scores=cross_val_score(model3,digits_X,digits_y,cv=5)
print('Cross-validation score for SVC:')
print(scores.mean())


loocv=LeaveOneOut()
scores=cross_val_score(model,digits_X,digits_y,cv=loocv)
print('Leave-One-Out Cross-validation score for Logistic Regression:')
print(scores.mean())
scores=cross_val_score(model2,digits_X,digits_y,cv=loocv)
print('Leave-One-Out Cross-validation score for KNN:')
print(scores.mean())
scores=cross_val_score(model3,digits_X,digits_y,cv=loocv)
print('Leave-One-Out Cross-validation score for SVC:')
print(scores.mean())
