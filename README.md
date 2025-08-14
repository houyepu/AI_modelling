# Sentiment Analysis Inference Server

This project demonstrates integrating a machine learning model into a simple production-like system.  
It loads a pre-trained Hugging Face Transformers sentiment analysis model and exposes it via a Flask REST API.

## Features
- Loads pre-trained Transformer model (`distilbert-base-uncased-finetuned-sst-2-english`).
- Exposes `/predict` endpoint for real-time inference.
- Lightweight (<200 lines of Python).
- Easy to deploy locally or in Docker.

## Installation
```bash

cd sentiment-server
pip install -r requirements.txt
