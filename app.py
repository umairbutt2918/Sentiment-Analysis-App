
from flask import Flask, render_template, request, jsonify
import pickle, os, traceback
import models_utils

app = Flask(__name__)
BASE_DIR = os.path.dirname(__file__)
LOG_MODEL = os.path.join(BASE_DIR, "logistic_regression_model.pkl")
GB_MODEL = os.path.join(BASE_DIR, "gradient_boosting_model.pkl")
VEC = os.path.join(BASE_DIR, "vectorizer.pkl")

models = {"log": None, "gb": None, "vec": None}

def load_models():
    try:
        if models["vec"] is None:
            with open(VEC, "rb") as f:
                models["vec"] = pickle.load(f)
        if models["log"] is None and os.path.exists(LOG_MODEL):
            with open(LOG_MODEL, "rb") as f:
                models["log"] = pickle.load(f)
        if models["gb"] is None and os.path.exists(GB_MODEL):
            with open(GB_MODEL, "rb") as f:
                models["gb"] = pickle.load(f)
        return True, None
    except Exception as e:
        return False, str(e) + "\n" + traceback.format_exc()

@app.route("/", methods=["GET","POST"])
def index():
    if request.method=="POST":
        ok, err = load_models()
        if not ok:
            return render_template("index.html", error="Model load error: "+err)
        review = request.form.get("review","").strip()
        model_choice = request.form.get("model","Logistic Regression")
        if not review:
            return render_template("index.html", error="Please enter a review.")
        try:
            X = models["vec"].transform([review])
            model = models["gb"] if model_choice=="Gradient Boosting" else models["log"]
            if model is None:
                return render_template("index.html", error="Selected model file not found.")
            pred = int(model.predict(X)[0])
            sentiment = "Positive 😄" if pred==1 else "Negative 😞"
            return render_template("index.html", sentiment=sentiment, review=review)
        except Exception as e:
            return render_template("index.html", error="Prediction error: "+str(e))
    return render_template("index.html")

@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.get_json()
    review = data.get("review","")
    model_choice = data.get("model","Logistic Regression")
    ok, err = load_models()
    if not ok:
        return jsonify({"error":"model load error","detail":err}),500
    try:
        X = models["vec"].transform([review])
        model = models["gb"] if model_choice=="Gradient Boosting" else models["log"]
        if model is None:
            return jsonify({"error":"model not available"}),400
        pred = int(model.predict(X)[0])
        sentiment = "positive" if pred==1 else "negative"
        return jsonify({"sentiment":sentiment})
    except Exception as e:
        return jsonify({"error":str(e)}),500

if __name__=="__main__":
    ok, err = load_models()
    if not ok:
        print("Warning: model load failed:", err)
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT",5000)), debug=True)
