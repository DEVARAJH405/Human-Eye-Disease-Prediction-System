# app.py
import os
# --- Quiet TF logs (set early, before importing tensorflow) ---
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'   # 0=all, 1=INFO, 2=WARNING, 3=ERROR
# If you want identical numeric behavior without oneDNN optimizations, uncomment:
# os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import streamlit as st
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v3 import preprocess_input
import numpy as np
import tempfile
import os
import pickle
import matplotlib.pyplot as plt

# import your recommendation texts from recommendation.py
# ensure recommendation.py defines cnv, dme, drusen, normal
from recommendation import cnv, dme, drusen, normal

# ---------------- Cache wrapper for model loading ----------------
# Try to use st.cache_resource (newer Streamlit), fallback to st.cache
try:
    cache_decorator = st.cache_resource
except Exception:
    # older Streamlit
    cache_decorator = lambda *a, **kw: st.cache(allow_output_mutation=True)

@cache_decorator
def load_model_cached(path="Trained_Model.keras"):
    # Clear previous session to be safe (avoids TF graph issues)
    try:
        tf.keras.backend.clear_session()
    except Exception:
        pass
    # compile=False speeds up load when only doing inference
    model = tf.keras.models.load_model(path, compile=False)
    return model

# --- Sidebar and page selection ---
st.set_page_config(layout="centered", page_title="OCT Retinal Analysis")
st.sidebar.title("Dashboard")
app_mode = st.sidebar.selectbox(
    "Select Page",
    ["Home", "About", "Disease Identification", "Model Performance"]
)

# ------------------ HOME --------------------
if app_mode == "Home":
    st.markdown("""
    ## **OCT Retinal Analysis Platform**

#### **Welcome to the Retinal OCT Analysis Platform**

**Optical Coherence Tomography (OCT)** is a powerful imaging technique that provides high-resolution cross-sectional images of the retina, allowing for early detection and monitoring of various retinal diseases. Each year, over 30 million OCT scans are performed, aiding in the diagnosis and management of eye conditions that can lead to vision loss, such as choroidal neovascularization (CNV), diabetic macular edema (DME), and age-related macular degeneration (AMD).

--- 

**Key Features**
- Automated image analysis: Normal, CNV, DME, Drusen
- Upload and analyze OCT scans quickly
    """)

# ------------------ ABOUT --------------------
elif app_mode == "About":
    st.header("About")
    st.markdown("""
    Retinal optical coherence tomography (OCT) dataset and details.
    (Your About text can go here — same as in your original app.)
    """)

# ------------------ DISEASE IDENTIFICATION --------------------
elif app_mode == "Disease Identification":
    st.header("Welcome to the Retinal OCT Analysis Platform")
    test_image = st.file_uploader("Upload your Image:", type=["jpg", "jpeg", "png"])
    temp_file_path = None

    if test_image is not None:
        # Save uploaded file to temp file and keep its path
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(test_image.name)[1]) as tmp_file:
            tmp_file.write(test_image.read())
            temp_file_path = tmp_file.name

    def model_prediction(test_image_path):
        """
        Loads model from Trained_Model.keras (cached) and returns predicted index
        """
        try:
            model = load_model_cached("Trained_Model.keras")
        except Exception as e:
            st.error(f"Could not load model: {e}")
            return None
        img = tf.keras.utils.load_img(test_image_path, target_size=(224, 224))
        x = tf.keras.utils.img_to_array(img)
        x = np.expand_dims(x, axis=0)
        x = preprocess_input(x)
        preds = model.predict(x)
        return int(np.argmax(preds))

    if st.button("Predict") and test_image is not None:
        with st.spinner("Please Wait..."):
            idx = model_prediction(temp_file_path)
            if idx is None:
                st.stop()
            class_name = ['CNV', 'DME', 'DRUSEN', 'NORMAL']
            st.success(f"Model predicts: **{class_name[idx]}**")
            # Show image and recommendation
            with st.expander("Learn More"):
                if idx == 0:
                    st.write("OCT scan showing *CNV with subretinal fluid.*")
                    st.image(test_image)
                    st.markdown(cnv)
                elif idx == 1:
                    st.write("OCT scan showing *DME with retinal thickening and intraretinal fluid.*")
                    st.image(test_image)
                    st.markdown(dme)
                elif idx == 2:
                    st.write("OCT scan showing *drusen deposits in early AMD.*")
                    st.image(test_image)
                    st.markdown(drusen)
                elif idx == 3:
                    st.write("OCT scan showing a *normal retina with preserved foveal contour.*")
                    st.image(test_image)
                    st.markdown(normal)

# ------------------ MODEL PERFORMANCE --------------------
elif app_mode == "Model Performance":
    st.header("📊 Model Performance & Training History")

    from sklearn.metrics import confusion_matrix, classification_report

    # ------------- Plot training history if available --------------
    hist_path_candidates = ["Training_history.pkl", "Training_history.pickle", "history.pkl", "history.json"]
    history = None
    loaded_hist_path = None
    for hf in hist_path_candidates:
        if os.path.exists(hf):
            try:
                if hf.endswith((".pkl", ".pickle")):
                    with open(hf, "rb") as f:
                        history = pickle.load(f)
                elif hf.endswith(".json"):
                    import json
                    with open(hf, "r") as f:
                        history = json.load(f)
                if hasattr(history, "history"):
                    history = history.history
                loaded_hist_path = hf
                break
            except Exception as e:
                st.warning(f"Found {hf} but failed to load: {e}")

    if history is not None and isinstance(history, dict):
        st.success(f"Loaded training history from `{loaded_hist_path}`")
        # Accuracy plot
        fig_acc, ax_acc = plt.subplots()
        acc_key = next((k for k in history.keys() if "acc" in k.lower() and not k.lower().startswith("val")), None)
        val_acc_key = next((k for k in history.keys() if k.lower().startswith("val") and "acc" in k.lower()), None)
        if acc_key:
            ax_acc.plot(history[acc_key], marker="o", label="train")
        if val_acc_key:
            ax_acc.plot(history[val_acc_key], marker="o", label="val")
        ax_acc.set_title("Accuracy")
        ax_acc.set_xlabel("Epoch")
        ax_acc.set_ylabel("Accuracy")
        ax_acc.legend()
        st.pyplot(fig_acc)

        # Loss plot
        fig_loss, ax_loss = plt.subplots()
        loss_key = next((k for k in history.keys() if k.lower().startswith("loss") and not k.lower().startswith("val")), None)
        val_loss_key = next((k for k in history.keys() if k.lower().startswith("val") and "loss" in k.lower()), None)
        if loss_key:
            ax_loss.plot(history[loss_key], marker="o", label="train")
        if val_loss_key:
            ax_loss.plot(history[val_loss_key], marker="o", label="val")
        ax_loss.set_title("Loss")
        ax_loss.set_xlabel("Epoch")
        ax_loss.set_ylabel("Loss")
        ax_loss.legend()
        st.pyplot(fig_loss)

        # final metrics table
        last_epoch_vals = {k: (v[-1] if isinstance(v, (list, tuple, np.ndarray)) else v) for k, v in history.items()}
        if last_epoch_vals:
            st.subheader("Last-epoch metrics")
            import pandas as pd
            st.table(pd.DataFrame.from_dict(last_epoch_vals, orient="index", columns=["value"]))
    else:
        st.info("No training history file found in project folder. If you have one, name it `Training_history.pkl` or `history.pkl`.")

    st.markdown("---")
    st.subheader("Evaluate model on test dataset")

    # Default test dataset path - adjust if your folder has a different name
    default_test_path = "Dataset - train+val+test/test"
    test_path = st.text_input("Path to test dataset folder (must contain subfolders CNV,DME,DRUSEN,NORMAL):",
                              value=default_test_path)

    evaluate_now = st.button("Evaluate on test folder")
    if evaluate_now:
        # Load model using cached loader
        try:
            model = load_model_cached("Trained_Model.keras")
            st.success("Model loaded successfully!")
        except Exception as e:
            st.error(f"Could not load model: {e}")
            st.stop()

        # Prepare dataset
        try:
            img_size = (224, 224)
            batch_size = 32
            test_ds = tf.keras.preprocessing.image_dataset_from_directory(
                test_path,
                labels="inferred",
                label_mode="int",
                image_size=img_size,
                batch_size=batch_size,
                shuffle=False
            )
        except Exception as e:
            st.error(f"Failed to create dataset from `{test_path}`: {e}")
            st.stop()

        class_names = test_ds.class_names  # e.g. ['CNV','DME','DRUSEN','NORMAL']
        st.write("Detected classes:", class_names)

        # Predict on test dataset
        y_true = []
        y_pred = []
        try:
            for batch_images, batch_labels in test_ds:
                x = preprocess_input(batch_images.numpy())
                preds = model.predict(x)
                preds_idx = np.argmax(preds, axis=1)
                y_pred.extend(preds_idx.tolist())
                y_true.extend(batch_labels.numpy().tolist())
        except Exception as e:
            st.error(f"Error while predicting: {e}")
            st.stop()

        y_true = np.array(y_true)
        y_pred = np.array(y_pred)

        # Accuracy
        accuracy = float(np.mean(y_true == y_pred))
        st.metric("Test Accuracy", f"{accuracy*100:.2f}%")

        # Confusion matrix
        st.subheader("Confusion Matrix")
        cm = confusion_matrix(y_true, y_pred)
        try:
            import seaborn as sns
            fig_cm, ax_cm = plt.subplots(figsize=(6, 5))
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
            ax_cm.set_xlabel("Predicted")
            ax_cm.set_ylabel("True")
            st.pyplot(fig_cm)
        except Exception:
            # fallback if seaborn not available
            fig_cm, ax_cm = plt.subplots(figsize=(6, 5))
            ax_cm.imshow(cm, interpolation="nearest", aspect="auto")
            ax_cm.set_xticks(range(len(class_names)))
            ax_cm.set_xticklabels(class_names, rotation=45)
            ax_cm.set_yticks(range(len(class_names)))
            ax_cm.set_yticklabels(class_names)
            for i in range(cm.shape[0]):
                for j in range(cm.shape[1]):
                    ax_cm.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > cm.max()/2 else "black")
            st.pyplot(fig_cm)

        # Classification report
        st.subheader("Classification Report")
        report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)
        import pandas as pd
        df_report = pd.DataFrame(report).transpose()
        st.dataframe(df_report)

    st.markdown("### Notes")
    st.markdown("""
    - If you want epoch-by-epoch training graphs, save your training history during training:
    ```py
    history = model.fit(...)
    import pickle
    with open("Training_history.pkl", "wb") as f:
        pickle.dump(history.history, f)
    ```
    - Ensure `Trained_Model.keras` and `Training_history.pkl` are in the same folder as `app.py`.
    - Test dataset folder must be structured as:
      ```
      Dataset - train+val+test/
          test/
              CNV/
              DME/
              DRUSEN/
              NORMAL/
      ```
    """)

# Clean up temporary file if present (optional)
try:
    if 'temp_file_path' in locals() and temp_file_path is not None:
        # Optionally delete the temp file after use:
        # os.remove(temp_file_path)
        pass
except Exception:
    pass
