import os
import uuid
from datetime import datetime, timezone

from flask import Flask, render_template, request
from dotenv import load_dotenv

from azure.ai.textanalytics import TextAnalyticsClient
from azure.core.credentials import AzureKeyCredential

from azure.cosmos import CosmosClient, PartitionKey

# Load .env variables
load_dotenv()

app = Flask(__name__)

# ---- Azure Text Analytics client ----
language_endpoint = os.getenv("LANGUAGE_ENDPOINT")
language_key = os.getenv("LANGUAGE_KEY")

text_analytics_client = TextAnalyticsClient(
    endpoint=language_endpoint,
    credential=AzureKeyCredential(language_key)
)

# ---- Cosmos DB client ----
cosmos_endpoint = os.getenv("COSMOS_ENDPOINT")
cosmos_key = os.getenv("COSMOS_KEY")
cosmos_db_name = os.getenv("COSMOS_DB_NAME", "SentimentDB")
cosmos_container_name = os.getenv("COSMOS_CONTAINER_NAME", "Feedback")

cosmos_client = CosmosClient(cosmos_endpoint, credential=cosmos_key)

# Create database + container if they don't exist
database = cosmos_client.create_database_if_not_exists(id=cosmos_db_name)
container = database.create_container_if_not_exists(
    id=cosmos_container_name,
    partition_key=PartitionKey(path="/sentimentLabel"),
)


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    error = None

    if request.method == "POST":
        text = request.form.get("textInput", "").strip()

        if not text:
            error = "Please enter some text to analyze."
        else:
            try:
                # Sentiment analysis
                response = text_analytics_client.analyze_sentiment(documents=[text])
                doc = response[0]

                sentiment_label = doc.sentiment
                scores = doc.confidence_scores

                # Extract key phrases
                kp_response = text_analytics_client.extract_key_phrases([text])
                key_phrases = list(kp_response[0].key_phrases)

                # Prepare Cosmos DB record
                item = {
                    "id": str(uuid.uuid4()),
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "inputText": text,
                    "sentimentLabel": sentiment_label,
                    "sentimentScores": {
                        "positive": scores.positive,
                        "neutral": scores.neutral,
                        "negative": scores.negative
                    },
                    "keyPhrases": key_phrases,
                    "source": "manual_input",
                    "userId": "demo-user"
                }

                # Save to Cosmos DB
                container.create_item(body=item)

                # Prepare data for HTML output
                result = {
                    "sentiment": sentiment_label,
                    "positive": scores.positive,
                    "neutral": scores.neutral,
                    "negative": scores.negative,
                    "key_phrases": key_phrases,
                    "text": text
                }

            except Exception as ex:
                error = f"Error calling Azure services: {ex}"

    return render_template("index.html", result=result, error=error)


if __name__ == "__main__":
    app.run(debug=True)
