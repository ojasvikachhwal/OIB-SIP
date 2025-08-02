import joblib

# Load the saved model and LabelEncoder
model = joblib.load('best_model.joblib')
le = joblib.load('label_encoder.joblib')

try:
    print("Enter measurements to predict the Iris species:")
    sepal_length = float(input("Sepal Length (cm): "))
    sepal_width = float(input("Sepal Width (cm): "))
    petal_length = float(input("Petal Length (cm): "))
    petal_width = float(input("Petal Width (cm): "))
    user_sample = [[sepal_length, sepal_width, petal_length, petal_width]]
    user_pred = le.inverse_transform(model.predict(user_sample))
    print(f'Predicted species for your input: {user_pred[0]}')
except Exception as e:
    print(f"Error: {e}. Please enter valid numbers for all measurements.") 