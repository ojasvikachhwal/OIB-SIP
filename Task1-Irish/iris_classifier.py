import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score
import joblib

# Load the dataset
df = pd.read_csv('Iris.csv')
df = df.drop('Id', axis=1)

# Encode the species labels
le = LabelEncoder()
df['Species'] = le.fit_transform(df['Species'])

# Split features and target
X = df.drop('Species', axis=1)
y = df['Species']

# Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Define models to evaluate
models = {
    'Logistic Regression': LogisticRegression(max_iter=200, random_state=42),
    'Decision Tree': DecisionTreeClassifier(random_state=42),
    'K-Nearest Neighbors': KNeighborsClassifier(),
    'SVM': SVC(random_state=42),
    'Random Forest': RandomForestClassifier(random_state=42)
}

accuracies = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    accuracies[name] = acc
    print(f'\n{name}')
    print('Accuracy:', acc)
    print('Classification Report:\n', classification_report(y_test, y_pred, target_names=le.classes_))

# Find and save the best model
best_model_name = max(accuracies, key=accuracies.get)
best_model = models[best_model_name]
joblib.dump(best_model, 'best_model.joblib')
print(f'\nSaved the best model: {best_model_name} to best_model.joblib')

# Example: Predict a new sample with the best model
sample = [[5.1, 3.5, 1.4, 0.2]]
loaded_model = joblib.load('best_model.joblib')
predicted_class = le.inverse_transform(loaded_model.predict(sample))
print(f'\nPredicted species for {sample} using {best_model_name}: {predicted_class[0]}')

# Ask user for input and predict
try:
    print("\nEnter measurements to predict the Iris species:")
    sepal_length = float(input("Sepal Length (cm): "))
    sepal_width = float(input("Sepal Width (cm): "))
    petal_length = float(input("Petal Length (cm): "))
    petal_width = float(input("Petal Width (cm): "))
    user_sample = [[sepal_length, sepal_width, petal_length, petal_width]]
    user_pred = le.inverse_transform(loaded_model.predict(user_sample))
    print(f'Predicted species for your input: {user_pred[0]}')
except Exception as e:
    print(f"Error: {e}. Please enter valid numbers for all measurements.") 