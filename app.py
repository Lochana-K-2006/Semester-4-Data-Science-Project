from flask import Flask, render_template, request, jsonify
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image
import io
from textblob import TextBlob  # type: ignore

app = Flask(__name__)

# IMAGE MODEL 
model = tf.keras.models.load_model('model/emotion_model.h5')

emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

emoji_map = {
    'Angry': '😡',
    'Disgust': '🤢',
    'Fear': '😨',
    'Happy': '😊',
    'Neutral': '😐',
    'Sad': '😢',
    'Surprise': '😲'
}

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

# ROUTES 
@app.route('/')
def home():
    return render_template('home.html')

@app.route('/create')
def create():
    return render_template('index.html')

@app.route('/dashboard')
def dashboard():
    return render_template('index.html')

@app.route('/image')
def image_page():
    return render_template('image.html')

@app.route('/webcam')
def webcam_page():
    return render_template('webcam.html')

@app.route('/text')
def text_page():
    return render_template('text.html')


# IMAGE WEBCAM 
@app.route('/predict', methods=['POST'])
def predict():
    try:
        if 'file' not in request.files:
            return jsonify({'emotion': 'Error', 'emoji': '❌'})

        image = Image.open(
            io.BytesIO(request.files['file'].read())
        ).convert('RGB')

        img_cv = np.array(image)
        gray = cv2.cvtColor(img_cv, cv2.COLOR_RGB2GRAY)

        faces = face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=4, minSize=(80, 80)
        )

        if len(faces) == 0:
            return jsonify({'emotion': 'Error', 'emoji': '❌'})

        (x, y, w, h) = max(faces, key=lambda b: b[2] * b[3])
        face = gray[y:y + h, x:x + w]
        face = cv2.resize(face, (48, 48))

        img_array = np.expand_dims(np.expand_dims(face, -1), 0) / 255.0

        prediction = model.predict(img_array)[0]
        confidence = float(np.max(prediction)) * 100
        emotion = emotion_labels[np.argmax(prediction)]

        return jsonify({
            'emotion': emotion,
            'emoji': emoji_map[emotion],
            'confidence': round(confidence, 2)
        })

    except Exception as e:
        return jsonify({
            'emotion': 'Error',
            'emoji': '❌',
            'message': str(e)
        })


# TEXT EMOTION 
@app.route('/predict_text', methods=['POST'])
def predict_text():
    data = request.get_json()
    text = data.get('text', '').strip()

    if not text:
        return jsonify({
            'emotion': 'Neutral',
            'emoji': emoji_map['Neutral']
        })

    blob = TextBlob(text)
    polarity = blob.sentiment.polarity

    if polarity > 0.3:
        emotion = 'Happy'
    elif polarity < -0.1:
        emotion = 'Sad'
    else:
        emotion = 'Neutral'

    return jsonify({
        'emotion': emotion,
        'emoji': emoji_map[emotion]
    })


# MAIN 
if __name__ == '__main__':
    app.run(debug=True)
