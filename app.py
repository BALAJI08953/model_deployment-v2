import pickle
from flask import Flask, render_template, request

vectorizer = pickle.load(open("models/cv.pkl", "rb"))
model = pickle.load(open("models/clf.pkl", "rb"))

app = Flask(__name__)


@app.route("/")
def home():
    return render_template("index.html", email_text="", predictions="")


@app.route("/predict", methods=["POST"])
def predict():
    email_text = request.form.get("email_text", "")
    tokenized_email = vectorizer.transform([email_text])
    raw_pred = model.predict(tokenized_email)[0]
    predictions = "SPAM" if raw_pred == 1 else "NOT SPAM"

    return render_template(
        "index.html",
        email_text=email_text,
        predictions=predictions,
    )


if __name__ == "__main__":
    app.run(debug=True)