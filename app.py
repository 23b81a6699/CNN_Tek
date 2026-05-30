import streamlit as st
import numpy as np
import cv2

from tensorflow.keras.models import load_model

model = load_model("models/cnn_model.keras")

st.set_page_config(
    page_title="Cat Dog Classifier",
    layout="centered"
)

st.title("🐱 Cat vs 🐶Dog Classification")

uploaded_file = st.file_uploader(
    "Upload Image",
    type=["jpg","png","jpeg"]
)

if uploaded_file is not None:

    file_bytes = np.asarray(
        bytearray(uploaded_file.read()),
        dtype=np.uint8
    )

    image = cv2.imdecode(
        file_bytes,
        1
    )

    st.image(
        image,
        channels="BGR"
    )

    img = cv2.resize(
        image,
        (128,128)
    )

    img = img/255.0

    img = np.expand_dims(
        img,
        axis=0
    )

    prediction = model.predict(img)

    if prediction[0][0] > 0.5:

        st.success("🐶 Dog")

    else:

        st.success("🐱 Cat")