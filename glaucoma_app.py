import streamlit as st
import tensorflow as tf
import numpy as np
import os
import tempfile
from PIL import Image, ImageOps
import matplotlib.pyplot as plt
import cv2
from fpdf import FPDF

st.set_option('client.showErrorDetails', True)


st.set_page_config(page_title="Glaucoma Detector", layout="wide")

@st.cache_resource
def load_model():
    return tf.keras.models.load_model('my_model2.h5', compile=False)

model = load_model()
model.build((None, 100, 100, 3))    
model(tf.zeros((1, 100, 100, 3)))    

def preprocess_image(image_data):
    image = ImageOps.fit(image_data, (100, 100), Image.Resampling.LANCZOS)
    image = image.convert('RGB')
    image_np = np.asarray(image).astype(np.float32) / 255.0
    return image, image_np[np.newaxis, ...]


def predict_and_explain(img_tensor):
    prediction = model.predict(img_tensor)[0][0]
    return prediction


def grad_cam(image_array):
    img_tensor = tf.convert_to_tensor(image_array[np.newaxis, ...])
    last_conv_layer = None
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            last_conv_layer = layer
            break

    if last_conv_layer is None:
        st.error("No Conv2D layer found in model.")
        return None

    grad_model = tf.keras.models.Model(
        [model.input],                         
        [last_conv_layer.output, model.output] 
    )

    with tf.GradientTape() as tape:
        conv_output, preds = grad_model(img_tensor)
        loss = preds[:, 0]

    grads = tape.gradient(loss, conv_output)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_output = conv_output[0]
    heatmap = tf.reduce_sum(pooled_grads * conv_output, axis=-1)
    heatmap = np.maximum(heatmap, 0)
    heatmap = heatmap / (np.max(heatmap) + 1e-10)

    return heatmap


def overlay_heatmap(heatmap, original_img):
    heatmap = cv2.resize(heatmap, (original_img.size[0], original_img.size[1]))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    superimposed_img = cv2.addWeighted(np.array(original_img), 0.6, heatmap, 0.4, 0)
    return Image.fromarray(superimposed_img)


def generate_pdf(image, diagnosis, confidence):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", size=12)
    pdf.cell(200, 10, txt="Glaucoma Detection Report", ln=True, align='C')
    pdf.cell(200, 10, txt=f"Diagnosis: {diagnosis}", ln=True)
    pdf.cell(200, 10, txt=f"Confidence Score: {confidence:.2f}", ln=True)
    
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        image.save(tmp.name)
        pdf.image(tmp.name, x=10, y=40, w=180)

    return bytes(pdf.output(dest='S'))

if 'history' not in st.session_state:
    st.session_state['history'] = []


st.title("👁️ Glaucoma Detector")
st.markdown("Upload one or more fundus images to analyze signs of glaucoma.")

uploaded_files = st.file_uploader("Upload images (JPG)", type=["jpg"], accept_multiple_files=True)

if uploaded_files:
    for uploaded_file in uploaded_files:
        image = Image.open(uploaded_file)
        pre_img, img_tensor = preprocess_image(image)
        confidence = predict_and_explain(img_tensor)
        st.write(f"Raw model output (confidence): {confidence}")


        diagnosis = "Signs of Glaucoma Detected [consult a opthamalogisgt]" if confidence < 0.3 else "No Glaucoma Detected [ok]"
        st.image(image, caption=f"Original Image", width=300)
        st.write(f"**Diagnosis:** {diagnosis}")
        st.write(f"**Confidence Score:** {confidence:.2f}")

        # Grad-CAM Heatmap
        heatmap = grad_cam(img_tensor[0])
        heatmap_img = overlay_heatmap(heatmap, pre_img)
        st.image(heatmap_img, caption="Model Focus Heatmap", width=300)

        # Save to history
        st.session_state['history'].append({
            'name': uploaded_file.name,
            'diagnosis': diagnosis,
            'confidence': confidence,
            'image': image
        })

        # PDF Report Download
        pdf_data = generate_pdf(image, diagnosis, confidence)
        st.download_button("📄 Download PDF Report", data=pdf_data, file_name=f"{uploaded_file.name}_report.pdf")


with st.sidebar:
    st.header("🧠 About Glaucoma")
    st.markdown("""
    Glaucoma is an eye disease that damages the optic nerve, often due to high pressure in the eye.
    It can lead to vision loss or blindness if not treated. Regular screening is important.
    """)

    st.markdown("---")
    st.subheader("📜 Diagnosis History")
    for record in st.session_state['history'][-5:][::-1]:
        st.write(f"**{record['name']}**")
        st.text(f"{record['diagnosis']} | Confidence: {record['confidence']:.2f}")

st.write("Model Summary:")
model.summary(print_fn=lambda x: st.text(x))
model.summary( )



        
        
