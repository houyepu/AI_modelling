from flask import Flask, request, jsonify
from transformers import pipeline

# Initialize Flask app
app = Flask(__name__)

# Load pre-trained sentiment analysis model
# This happens only once when the server starts
sentiment_pipeline = pipeline("sentiment-analysis")

@app.route("/")
def home():
    return jsonify({
        "message": "Welcome to the Sentiment Analysis Inference Server",
        "usage": "Send POST requests to /predict with JSON {'text': 'your sentence'}"
    })

@app.route("/predict", methods=["POST"])
def predict():
    # Parse request JSON
    data = request.get_json(force=True)
    if not data or "text" not in data:
        return jsonify({"error": "Please provide 'text' in JSON body"}), 400

    # Get the text from the request
    text = data["text"]

    # Run inference
    try:
        result = sentiment_pipeline(text)[0]
        return jsonify({
            "label": result["label"],
            "score": float(result["score"])
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    # Run on localhost:5000
    app.run(host="0.0.0.0", port=5000)
