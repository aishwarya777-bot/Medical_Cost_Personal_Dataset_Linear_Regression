import os
import pickle
import numpy as np
from flask import Flask, request, render_template_string

app = Flask(__name__)

# Load the trained linear regression model [cite: 1]
MODEL_PATH = "linear_pkl.pkl"
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

# Combined HTML & Tailwind CSS UI Template
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Health Insurance Cost Predictor</title>
    <script src="https://cdn.jsdelivr.net/npm/@tailwindcss/browser@4"></script>
    <style>
        body {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        }
    </style>
</head>
<body class="min-h-screen flex items-center justify-center p-6 text-gray-800">

    <div class="bg-white/90 backdrop-blur-md shadow-2xl rounded-2xl max-w-lg w-full p-8 border border-white/20">
        <h1 class="text-3xl font-extrabold text-center bg-gradient-to-r from-indigo-600 to-purple-600 bg-clip-text text-transparent mb-2">
            Cost Predictor
        </h1>
        <p class="text-sm text-gray-500 text-center mb-8">Enter your details below to estimate health insurance charges.</p>

        <form action="/predict" method="POST" class="space-y-5">
            
            <div class="grid grid-cols-2 gap-4">
                <div>
                    <label class="block text-xs font-semibold text-gray-600 uppercase mb-1">Age</label>
                    <input type="number" name="age" required min="1" max="120" value="{{ age if age else '' }}"
                        class="w-full px-4 py-2.5 rounded-lg border border-gray-300 focus:ring-2 focus:ring-indigo-400 focus:outline-none transition">
                </div>
                <div>
                    <label class="block text-xs font-semibold text-gray-600 uppercase mb-1">BMI</label>
                    <input type="number" name="bmi" step="0.1" required min="10" max="60" value="{{ bmi if bmi else '' }}"
                        class="w-full px-4 py-2.5 rounded-lg border border-gray-300 focus:ring-2 focus:ring-indigo-400 focus:outline-none transition">
                </div>
            </div>

            <div class="grid grid-cols-2 gap-4">
                <div>
                    <label class="block text-xs font-semibold text-gray-600 uppercase mb-1">Children</label>
                    <input type="number" name="children" required min="0" max="10" value="{{ children if children is not none else '' }}"
                        class="w-full px-4 py-2.5 rounded-lg border border-gray-300 focus:ring-2 focus:ring-indigo-400 focus:outline-none transition">
                </div>
                <div>
                    <label class="block text-xs font-semibold text-gray-600 uppercase mb-1">Sex</label>
                    <select name="sex" class="w-full px-4 py-2.5 rounded-lg border border-gray-300 focus:ring-2 focus:ring-indigo-400 focus:outline-none transition bg-white">
                        <option value="0" {% if sex == 0 %}selected{% endif %}>Female</option>
                        <option value="1" {% if sex == 1 %}selected{% endif %}>Male</option>
                    </select>
                </div>
            </div>

            <div>
                <label class="block text-xs font-semibold text-gray-600 uppercase mb-1">Smoker Status</label>
                <select name="smoker" class="w-full px-4 py-2.5 rounded-lg border border-gray-300 focus:ring-2 focus:ring-indigo-400 focus:outline-none transition bg-white">
                    <option value="0" {% if smoker == 0 %}selected{% endif %}>No</option>
                    <option value="1" {% if smoker == 1 %}selected{% endif %}>Yes</option>
                </select>
            </div>

            <div>
                <label class="block text-xs font-semibold text-gray-600 uppercase mb-1">Region</label>
                <select name="region" class="w-full px-4 py-2.5 rounded-lg border border-gray-300 focus:ring-2 focus:ring-indigo-400 focus:outline-none transition bg-white">
                    <option value="0" {% if region == 0 %}selected{% endif %}>Northeast</option>
                    <option value="1" {% if region == 1 %}selected{% endif %}>Northwest</option>
                    <option value="2" {% if region == 2 %}selected{% endif %}>Southeast</option>
                    <option value="3" {% if region == 3 %}selected{% endif %}>Southwest</option>
                </select>
            </div>

            <button type="submit" 
                class="w-full mt-2 bg-gradient-to-r from-indigo-600 to-purple-600 hover:from-indigo-700 hover:to-purple-700 text-white font-bold py-3 px-4 rounded-lg shadow-lg hover:shadow-xl transition transform hover:-translate-y-0.5 cursor-pointer">
                Calculate Estimate
            </button>
        </form>

        {% if prediction_text %}
        <div class="mt-6 p-4 bg-green-50 border border-green-200 rounded-xl text-center">
            <p class="text-xl font-bold text-green-700 animate-pulse">{{ prediction_text }}</p>
        </div>
        {% endif %}

        {% if error_text %}
        <div class="mt-6 p-4 bg-red-50 border border-red-200 rounded-xl text-center">
            <p class="text-sm font-medium text-red-600">{{ error_text }}</p>
        </div>
        {% endif %}

    </div>

</body>
</html>
"""

@app.route("/", methods=["GET"])
def home():
    return render_template_string(HTML_TEMPLATE)

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Extract numerical features
        age = float(request.form.get("age"))
        bmi = float(request.form.get("bmi"))
        children = int(request.form.get("children"))
        
        # Categorical maps pulled straight from dropdown choices [cite: 1]
        sex = int(request.form.get("sex"))          
        smoker = int(request.form.get("smoker"))    
        region = int(request.form.get("region"))    

        # Arrange array based on expected model properties [cite: 1]
        features = np.array([[age, sex, bmi, children, smoker, region]])
        
        # Run prediction
        prediction = model.predict(features)[0]
        formatted_prediction = f"${prediction:,.2f}"

        return render_template_string(HTML_TEMPLATE, 
                                      prediction_text=f"Estimated Cost: {formatted_prediction}",
                                      age=age, bmi=bmi, children=children, sex=sex, smoker=smoker, region=region)
    
    except Exception as e:
        return render_template_string(HTML_TEMPLATE, error_text=f"Error processing input: {str(e)}")

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
