from flask import Flask, request, jsonify
from joblib import load
import numpy as np

app = Flask(__name__)

# Load the trained model
model = load('loan_approval_model.joblib')

@app.route('/predict', methods=['POST'])
def predict_loan():
    try:
        # Extract data from JSON body
        data = request.get_json()
        income = data['income']
        loan_amount = data['loan_amount']
        credit_score = data['credit_score']

        # Prepare input for prediction
        input_data = np.array([[income, loan_amount, credit_score]])
        prediction = model.predict(input_data)[0]

        # Return result
        return jsonify({
            "loan_approval": "Approved" if prediction == 1 else "Rejected"
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True)
