from flask import Flask, render_template, request, jsonify
from backend import predict_strength

app = Flask(__name__)

@app.get("/")
def home():
    return render_template("index.html")

@app.post("/predict")
def predict():
    payload = request.get_json(silent=True) or request.form
    password = payload.get("password", "")
    if not isinstance(password, str) or not password:
        return jsonify({"error": "Please enter a password to check."}), 400
    if len(password) > 256:
        return jsonify({"error": "Please enter no more than 256 characters."}), 400
    result = predict_strength(password)
    # Do not print, log, or persist the submitted password.
    return jsonify(result)

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
