from transformers import pipeline
# Load pre-trained emotion detection pipeline
emotion_classifier = pipeline("text-classification", model="j-hartmann/emotion-english-distilroberta-base", return_all_scores=True)

# Sample input
text = "I can't believe how amazing this day has been!"

# Predict emotions
results = emotion_classifier(text)

# Display results
for emotion_scores in results:
    print("Detected Emotions:")
    for score in emotion_scores:
        label = score['label']
        confidence = round(score['score'] * 100, 2)
        print(f"{label}: {confidence}%")
