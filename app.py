from flask import Flask, request, render_template
from keras.models import load_model
import pickle
import numpy as np
import os

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# load model & scaler
model = load_model(os.path.join(BASE_DIR, "model_ann.h5"), compile=False)
scaler = pickle.load(open(os.path.join(BASE_DIR, "scaler.pkl"), "rb"))

@app.route("/", methods=["GET", "POST"])
def home():
    result = None

    if request.method == "POST":
        longitude = float(request.form["longitude"])
        latitude = float(request.form["latitude"])
        houseage = float(request.form["houseage"])
        houserooms = float(request.form["houserooms"])
        totlabedrooms = float(request.form["totlabedrooms"])
        population = float(request.form["population"])
        households = float(request.form["households"])
        medianincome = float(request.form["medianincome"])
        oceanproximity = float(request.form["oceanproximity"])

        features = np.array([
            longitude, latitude, houseage, houserooms,
            totlabedrooms, population, households,
            medianincome, oceanproximity
        ]).reshape(1, -1)

        features_scaled = scaler.transform(features)
        price = model.predict(features_scaled)[0][0]
        result = round(price, 2)

    return render_template("index.html", result=result)

if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)
