from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load trained model
model = pickle.load(open('fraud_model.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():

    amount = float(request.form['amount'])
    city_pop = float(request.form['city_pop'])
    age = float(request.form['age'])

    features = np.array([[amount, city_pop, age]])

    prediction = model.predict(features)

    if prediction[0] == 1:
        result = "⚠ Fraudulent Transaction Detected"
    else:
        result = "✅ Legitimate Transaction"

    return render_template('index.html',
                           prediction_text=result)

if __name__ == "__main__":
    app.run(debug=True)