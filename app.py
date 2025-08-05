from flask import Flask, request, render_template
import pickle
import numpy as np


# Load the trained model
with open('lr_model.pkl', 'rb') as g:
    lr_model = pickle.load(g)

# Load the tokenizer
with open('vectorizer.pkl', 'rb') as f:
    vevectorizer = pickle.load(f)


# Create Flask app
app = Flask(__name__)

@app.route('/', methods=['GET'])
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    text = request.form['text']

    # Preprocess input
    arry = vevectorizer.transform([text])
    

    # Predict
    pred = lr_model.predict(arry)[0]
    if pred==0:
        result= "Human-Written"
    else:
        result = "AI-Written"
    return render_template('result.html', result=result)

if __name__ == '__main__':
    app.run(debug=True)
