from transformers import pipeline

classifier = pipeline(
    "sentiment-analysis",
    model="cardiffnlp/twitter-xlm-roberta-base-sentiment"
)

def analyze_comment(text):
    result = classifier(text)[0]
    label = result["label"]
    score = round(result["score"], 4)
    return label, score