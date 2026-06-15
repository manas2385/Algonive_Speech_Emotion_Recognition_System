import streamlit as st
import numpy as np
import pandas as pd
import librosa
import librosa.display
import matplotlib.pyplot as plt
import tempfile

from predict import predict_emotion

st.set_page_config(
    page_title="Speech Emotion Recognition System",
    page_icon="🎤",
    layout="wide"
)
with st.sidebar:
    st.title("Project Info")

    st.markdown("""
    ### Model Details

    - Deep Learning Based
    - Dataset: RAVDESS
    - Accuracy: 64.93%
    - Emotions Supported: 8

    ### Technologies

    - Python
    - TensorFlow
    - Librosa
    - Streamlit
    """)


st.title("🎤 Speech Emotion Recognition System")

st.markdown("""
Detect emotions from human speech using Deep Learning and Audio Signal Processing.
""")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Model Accuracy", "64.93%")

with col2:
    st.metric("Emotions", "8")

with col3:
    st.metric("Dataset Size", "1440")


if "history" not in st.session_state:
    st.session_state.history = []


emotion_descriptions = {
    "happy": "Positive and energetic emotional state.",
    "sad": "Low-energy and negative emotional state.",
    "angry": "High-energy and intense emotional state.",
    "fearful": "Emotion associated with uncertainty and concern.",
    "neutral": "Balanced emotional state.",
    "calm": "Relaxed and composed emotional state.",
    "disgust": "Emotion expressing rejection or aversion.",
    "surprised": "Reaction to unexpected events."
}


uploaded_file = st.file_uploader(
    "Upload WAV File",
    type=["wav"]
)

if uploaded_file:

    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".wav"
    ) as tmp:

        tmp.write(uploaded_file.read())
        file_path = tmp.name

    st.audio(file_path)

   
    emotion, confidence, probs = predict_emotion(
        file_path
    )

    st.subheader("🎯 Prediction Result")

    st.success(
        f"Detected Emotion: {emotion.upper()}"
    )

    st.metric(
        "Confidence Score",
        f"{confidence:.2%}"
    )

    st.session_state.history.append(
        emotion
    )

   
    st.subheader("📊 Emotion Probability Analysis")

    emotions = [
        "angry",
        "calm",
        "disgust",
        "fearful",
        "happy",
        "neutral",
        "sad",
        "surprised"
    ]

    prob_df = pd.DataFrame({
        "Emotion": emotions,
        "Probability": probs
    })

    prob_df = prob_df.sort_values(
        "Probability",
        ascending=False
    )

    st.bar_chart(
        prob_df.set_index("Emotion")
    )

    st.subheader("📋 Emotion Probability Table")
    st.dataframe(
        prob_df,
        use_container_width=True
    )

    st.subheader("🏆 Top 3 Predicted Emotions")

    top3 = prob_df.head(3)

    st.table(top3)

  
    audio, sr = librosa.load(
        file_path,
        sr=None
    )

    
    st.subheader("📈 Audio Waveform")

    fig, ax = plt.subplots(
        figsize=(12,4)
    )

    librosa.display.waveshow(
        audio,
        sr=sr,
        ax=ax
    )

    ax.set_title("Waveform")

    st.pyplot(fig)

    
    st.subheader("🎵 Spectrogram")

    fig, ax = plt.subplots(
        figsize=(12,4)
    )

    spectrogram = librosa.amplitude_to_db(
        np.abs(librosa.stft(audio)),
        ref=np.max
    )

    img = librosa.display.specshow(
        spectrogram,
        sr=sr,
        x_axis='time',
        y_axis='log',
        ax=ax
    )

    plt.colorbar(
        img,
        ax=ax,
        format="%+2.0f dB"
    )

    ax.set_title("Spectrogram")

    st.pyplot(fig)

    
    st.subheader("🔥 MFCC Heatmap")

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sr,
        n_mfcc=40
    )

    fig, ax = plt.subplots(
        figsize=(12,4)
    )

    img = librosa.display.specshow(
        mfcc,
        x_axis='time',
        ax=ax
    )

    plt.colorbar(
        img,
        ax=ax
    )

    ax.set_title("MFCC Features")

    st.pyplot(fig)

  
    st.subheader("🤖 AI Insight")

    st.info(
        emotion_descriptions.get(
            emotion,
            "Emotion detected."
        )
    )

    if confidence > 0.80:

        st.success(
            f"High confidence prediction ({confidence:.2%})"
        )

    elif confidence > 0.60:

        st.warning(
            f"Moderate confidence prediction ({confidence:.2%})"
        )

    else:

        st.error(
            f"Low confidence prediction ({confidence:.2%})"
        )

   
    report = f"""
Speech Emotion Recognition Report

Detected Emotion: {emotion}

Confidence Score: {confidence:.2%}

Top 3 Emotions:

{top3.to_string(index=False)}
"""

    st.download_button(
        "📥 Download Prediction Report",
        report,
        file_name="emotion_report.txt"
    )

 
    st.subheader("🕒 Prediction History")

    st.write(
        st.session_state.history
    )


st.markdown("---")
st.markdown(
    "Developed using Deep Learning, Audio Signal Processing, Librosa, TensorFlow, and Streamlit."
)