import streamlit as st
import pandas as pd
import joblib
import string
import nltk
nltk.download('stopwords')
from nltk.corpus import stopwords

model=joblib.load('lr_tf.pkl')
vectorizer=joblib.load('tfidf_vectorizer.pkl')


st.title("🤗 Sentiment Analysis")
st.markdown("You just type we will know how you feel")


text=st.text_area("Say what you want to say")

stop_words = set(stopwords.words('english'))

def remove_punc(txt):
    return txt.translate(str.maketrans('', '', string.punctuation))

def remove_nums(txt):
    new = ""
    for i in txt:
        if not i.isdigit():
            new += i
    return new

def remove_emojis(txt):
    new = ""
    for i in txt:
        if i.isascii():
            new += i
    return new

def remove_stopwords(txt):
    words = txt.split()
    cleaned = [word for word in words if word not in stop_words]
    return " ".join(cleaned)

def preprocess(text):
    text = text.lower()
    text = remove_punc(text)
    text = remove_nums(text)
    text = remove_emojis(text)
    text = remove_stopwords(text)
    return text

if st.button("Predict"):
    if text.strip()=="":
        st.warning("Plz at least say something")
    
    else:
        preprocessed_text=preprocess(text)
        vectorized_text=vectorizer.transform([preprocessed_text])
        prediction=model.predict(vectorized_text)
        emotion_map = {
        0: "sadness",
        1: "joy",
        2: "love",
        3: "anger",
        4: "fear",
        5: "surprise"
        }

        emoji_map = {
            "sadness": "😢",
            "joy": "😊",
            "love": "❤️",
            "anger": "😡",
            "fear": "😨",
            "surprise": "😲"
        }

        prediction = model.predict(vectorized_text)[0]

        emotion = emotion_map[prediction]
        emoji = emoji_map[emotion]

        st.success(f"{emoji} {emotion.capitalize()}")