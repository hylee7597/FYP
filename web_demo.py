import streamlit as st
import joblib
import numpy as np
import pandas as pd
from PIL import Image
import html
import textwrap

# TensorFlow / Keras imports may differ by environment.
try:
    import tensorflow as tf
except Exception as exc:
    tf = None
    print(f"TensorFlow import failed: {type(exc).__name__}: {exc}")

keras = None
keras_backend_available = False
if tf is not None and hasattr(tf, 'keras') and hasattr(tf.keras, 'models'):
    try:
        keras = tf.keras
        keras_backend_available = True
    except Exception as exc:
        keras = None
        keras_backend_available = False
        print(f"TensorFlow Keras access failed: {type(exc).__name__}: {exc}")
else:
    keras = None
    keras_backend_available = False
    if tf is None:
        print('TensorFlow is unavailable; ANN and sequential models are disabled.')
    else:
        print('TensorFlow Keras backend is unavailable; ANN and sequential models are disabled.')

# Transformers / torch are optional because this Windows venv may have a broken PyTorch install.
TRANSFORMERS_AVAILABLE = True
TORCH_AVAILABLE = True
try:
    import torch
    from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification
except Exception as exc:
    TRANSFORMERS_AVAILABLE = False
    TORCH_AVAILABLE = False
    torch = None
    AutoTokenizer = None
    AutoModel = None
    AutoModelForSequenceClassification = None
    print(f"Transformer dependencies unavailable: {type(exc).__name__}: {exc}")



# =====================
# Load Artifacts with NumPy Compatibility
# =====================

def _patch_numpy_random_pickle_compat():
    """Patch numpy.random._pickle constructors for legacy pickle compatibility."""
    try:
        import numpy.random._pickle as np_pickle
    except Exception:
        return False

    def make_compat(orig_func):
        def compat_ctor(*args, **kwargs):
            if len(args) == 0:
                return orig_func(**kwargs)
            result = orig_func(args[0], **kwargs)
            if len(args) > 1 and args[1] is not None:
                try:
                    if hasattr(result, 'set_state'):
                        result.set_state(args[1])
                    elif hasattr(result, 'bit_generator'):
                        result.bit_generator.state = args[1]
                except Exception:
                    pass
            return result
        return compat_ctor

    for name in ('__randomstate_ctor', '__generator_ctor'):
        orig = getattr(np_pickle, name, None)
        if orig is not None:
            setattr(np_pickle, name, make_compat(orig))
    return True


def safe_joblib_load(filepath, required=True):
    """Load joblib file with fallback for NumPy compatibility issues."""
    try:
        return joblib.load(filepath)
    except ModuleNotFoundError as e:
        if 'numpy._core' in str(e) or 'numpy' in str(e):
            print(f"NumPy compatibility issue detected when loading {filepath}")
            import sys
            if 'numpy._core' in str(e):
                print("Attempting NumPy 2.0+ compatibility fix...")
                try:
                    import numpy._core as numpy_core
                except ImportError:
                    import numpy.core as numpy_core
                    sys.modules['numpy._core'] = numpy_core
            return joblib.load(filepath)
        if required:
            raise
        print(f"Optional artifact {filepath} failed to load: {type(e).__name__}: {e}")
        return None
    except TypeError as e:
        if '__randomstate_ctor' in str(e) or '__generator_ctor' in str(e):
            print(f"Legacy numpy random pickle compatibility issue detected when loading {filepath}: {e}")
            _patch_numpy_random_pickle_compat()
            try:
                return joblib.load(filepath)
            except Exception as inner_exc:
                if required:
                    raise
                print(f"Optional artifact {filepath} still failed after patch: {type(inner_exc).__name__}: {inner_exc}")
                return None
        if required:
            raise
        print(f"Optional artifact {filepath} failed to load: {type(e).__name__}: {e}")
        return None
    except Exception as e:
        if required:
            raise
        print(f"Optional artifact {filepath} failed to load: {type(e).__name__}: {e}")
        return None

scaler = safe_joblib_load('scaler.joblib')
# The old TF-IDF and character vectorizer artifacts are no longer required for the BERT embedding pipeline.
tfidf = None
char_vectorizer = None
selected_feature_names = safe_joblib_load('selected_feature_names.joblib')
best_model_name = safe_joblib_load('best_model_name.joblib')
results_df = safe_joblib_load('results_df.joblib')

# Load ANN model (optional; app continues if Keras backend is unavailable)
# Cached so Streamlit's per-interaction reruns don't reload this from disk every time.
@st.cache_resource(show_spinner=False)
def _cached_load_ann_model():
    if not keras_backend_available:
        return None, 'No Keras backend available to load ann_model.h5; ANN and sequential Keras models are disabled.'
    try:
        return keras.models.load_model('ann_model.h5'), None
    except Exception as exc:
        return None, f"ANN model load failed: {type(exc).__name__}: {exc}"

ann_model, _ann_load_error = _cached_load_ann_model()
ann_available = ann_model is not None
if _ann_load_error:
    print(_ann_load_error)

# Load Transformer model and tokenizer


# Robust loading of Transformer model and tokenizer with auto-recovery if files are missing/corrupt

import os


def is_model_on_meta(model):
    if not TORCH_AVAILABLE or model is None:
        return False
    return any(p.device.type == 'meta' for p in model.parameters())

def download_and_save_model(model_name, save_dir):
    if not TRANSFORMERS_AVAILABLE:
        raise RuntimeError('Transformers/PyTorch are unavailable in this environment.')
    # Simply load model from HF hub and save - don't use device_map
    # This avoids meta tensor issues
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    model.eval()
    # Ensure we're on CPU before saving, using proper method for real tensors
    if next(model.parameters()).device.type != 'cpu':
        model = model.cpu()
    model.save_pretrained(save_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.save_pretrained(save_dir)
    return model, tokenizer

def validate_transformer_inference(model, tokenizer):
    if not TORCH_AVAILABLE:
        raise RuntimeError('Torch is unavailable in this environment.')
    # Run a tiny forward pass to catch corrupted or uninitialized weights early.
    sample_inputs = tokenizer(
        "sanity check",
        return_tensors='pt',
        padding=True,
        truncation=True,
        max_length=16
    )
    with torch.no_grad():
        outputs = model(**sample_inputs)

    logits = outputs.logits
    if getattr(logits, 'device', None) is not None and logits.device.type == 'meta':
        raise RuntimeError('Validation failed: model returned meta logits.')

    _ = logits.detach().cpu().numpy()


def reload_transformer_fallback(force_hub=False):
    """Attempt to reload the transformer model. If force_hub is True, skip local folders and load from HF hub."""
    global transformer_model, tokenizer, transformer_error, transformer_source, model_dir
    if not TRANSFORMERS_AVAILABLE:
        transformer_error = 'Transformers/PyTorch unavailable.'
        return False

    _cached_load_transformer_backend.clear()
    transformer_model, tokenizer, transformer_source, transformer_error = _cached_load_transformer_backend(force_hub=force_hub)
    if transformer_source and transformer_source.startswith('local:'):
        model_dir = transformer_source.split(':', 1)[1]
    return transformer_model is not None and tokenizer is not None

device = torch.device('cuda' if torch is not None and torch.cuda.is_available() else 'cpu')

def reshape_for_sequential_model(input_scaled, model):
    """Match the notebook's sequential training shape: (samples, time_steps, features_per_step)."""
    if not hasattr(model, 'input_shape') or len(model.input_shape) < 3:
        raise RuntimeError('Sequential model input shape is unavailable.')

    time_steps = int(model.input_shape[1])
    feature_dims = int(model.input_shape[2])
    expected_features = time_steps * feature_dims

    flat = np.asarray(input_scaled).reshape(1, -1)
    current_features = flat.shape[1]

    if current_features < expected_features:
        padding = np.zeros((1, expected_features - current_features), dtype=flat.dtype)
        flat = np.hstack([flat, padding])
    elif current_features > expected_features:
        flat = flat[:, :expected_features]

    return flat.reshape(1, time_steps, feature_dims)


@st.cache_resource(show_spinner=False)
def load_sequential_model(model_path):
    if keras_backend_available and keras is not None:
        try:
            return keras.models.load_model(model_path)
        except Exception as exc:
            raise RuntimeError(f"Failed to load sequential model '{model_path}': {type(exc).__name__}: {exc}") from exc
    raise RuntimeError('Keras backend is unavailable; sequential models are disabled.')


def build_confidence_bar_html(human_confidence, ai_confidence):
    human_width = max(0, min(100, float(human_confidence) * 100))
    ai_width = max(0, min(100, float(ai_confidence) * 100))
    html_block = f"""
<div style='margin-top:1em; padding-top:0.8em; border-top:1px solid rgba(255,255,255,0.16);'>
    <div style='display:flex; justify-content:space-between; font-size:0.95em; margin-bottom:0.35em; color:#eebbc3;'>
        <span>Human confidence</span><span>{human_width:.1f}%</span>
    </div>
    <div style='height:14px; border-radius:999px; overflow:hidden; background:rgba(255,255,255,0.12); box-shadow: inset 0 0 0 1px rgba(255,255,255,0.10);'>
        <div style='width:{human_width:.1f}%; height:100%; background:linear-gradient(90deg, #a084ca 0%, #d9c7ef 100%);'></div>
    </div>
    <div style='display:flex; justify-content:space-between; font-size:0.95em; margin:0.65em 0 0.35em; color:#eebbc3;'>
        <span>AI confidence</span><span>{ai_width:.1f}%</span>
    </div>
    <div style='height:14px; border-radius:999px; overflow:hidden; background:rgba(255,255,255,0.12); box-shadow: inset 0 0 0 1px rgba(255,255,255,0.10);'>
        <div style='width:{ai_width:.1f}%; height:100%; background:linear-gradient(90deg, #f4978e 0%, #ffc9c2 100%);'></div>
    </div>
</div>
"""
    return textwrap.dedent(html_block).strip()


# build_model_comparison_cards removed per user request


model_dir_candidates = ['transformer_model_finetuned', 'transformer_model']
model_dir = next((path for path in model_dir_candidates if os.path.isdir(path)), 'transformer_model')
model_name = 'bert-base-uncased'  # Fallback if the local fine-tuned model is missing

transformer_model = None
tokenizer = None
transformer_error = None
transformer_source = None

bert_embedding_model = None
bert_embedder_error = None
bert_embedder_source = None

# Device used for in-app transformer inference and embedding extraction
device = torch.device('cuda' if torch is not None and torch.cuda.is_available() else 'cpu')


def try_load_transformer(model_ref, local_only):
    model = AutoModelForSequenceClassification.from_pretrained(
        model_ref,
        low_cpu_mem_usage=False,
        local_files_only=local_only,
    )
    model.eval()
    tok = AutoTokenizer.from_pretrained(model_ref, local_files_only=local_only)
    validate_transformer_inference(model, tok)
    return model, tok


# Cached so the actual from_pretrained() calls run once per process, not on every
# Streamlit rerun. Without this, every click reloaded the model from scratch, and a
# rerun cancelled mid-load (normal Streamlit behavior) could leave `tokenizer`
# permanently wiped to None for the rest of the session.
@st.cache_resource(show_spinner=False)
def _cached_load_transformer_backend(force_hub=False):
    if not TRANSFORMERS_AVAILABLE:
        return None, None, None, 'Transformer features disabled because torch/transformers could not be imported.'

    last_error = None
    if not force_hub:
        for candidate_dir in model_dir_candidates:
            if not os.path.isdir(candidate_dir):
                continue
            try:
                model, tok = try_load_transformer(candidate_dir, local_only=True)
                return model, tok, f'local:{candidate_dir}', None
            except Exception as exc:
                last_error = exc

    local_error = (
        f"Local checkpoint load failed: {type(last_error).__name__}: {last_error}"
        if last_error is not None
        else "No local transformer checkpoint directory found."
    )
    try:
        model, tok = try_load_transformer(model_name, local_only=False)
        print(f"Transformer fallback loaded from HF hub: {model_name}")
        return model, tok, f'hub:{model_name}', None
    except Exception as hub_exc:
        error = f"{local_error} | Hub fallback failed: {type(hub_exc).__name__}: {hub_exc}"
        print(f"Transformer model unavailable: {error}")
        return None, None, None, error


def ensure_transformer_backend(force_reload=False):
    global transformer_model, tokenizer, transformer_error, transformer_source, model_dir

    if force_reload:
        _cached_load_transformer_backend.clear()

    transformer_model, tokenizer, transformer_source, transformer_error = _cached_load_transformer_backend(force_hub=False)
    if transformer_source and transformer_source.startswith('local:'):
        model_dir = transformer_source.split(':', 1)[1]
    return transformer_model is not None and tokenizer is not None


ensure_transformer_backend(force_reload=False)


def try_load_bert_embedder(model_ref, local_only):
    if AutoModel is None:
        raise RuntimeError('AutoModel is unavailable. Cannot load BERT embedding model.')
    model = AutoModel.from_pretrained(model_ref, local_files_only=local_only)
    model.eval()
    return model


@st.cache_resource(show_spinner=False)
def _cached_load_bert_embedder():
    if not TRANSFORMERS_AVAILABLE:
        return None, None, 'BERT embedding features disabled because torch/transformers could not be imported.'

    last_error = None
    for candidate_dir in model_dir_candidates:
        if not os.path.isdir(candidate_dir):
            continue
        try:
            model = try_load_bert_embedder(candidate_dir, local_only=True)
            model.to(device)
            return model, f'local:{candidate_dir}', None
        except Exception as exc:
            last_error = exc

    try:
        model = try_load_bert_embedder(model_name, local_only=False)
        model.to(device)
        return model, f'hub:{model_name}', None
    except Exception as hub_exc:
        error = f"Local embedding load failed: {type(last_error).__name__}: {last_error} | Hub fallback failed: {type(hub_exc).__name__}: {hub_exc}"
        return None, None, error


def ensure_bert_embedder(force_reload=False):
    global bert_embedding_model, bert_embedder_error, bert_embedder_source

    if force_reload:
        _cached_load_bert_embedder.clear()

    bert_embedding_model, bert_embedder_source, bert_embedder_error = _cached_load_bert_embedder()
    return bert_embedding_model is not None


def get_bert_embedding(text):
    if tokenizer is None:
        ensure_transformer_backend(force_reload=False)
    if tokenizer is None:
        return None

    if not ensure_bert_embedder(force_reload=False):
        return None

    encoded = tokenizer(
        text,
        padding=True,
        truncation=True,
        max_length=512,
        return_tensors='pt'
    )
    encoded = {k: v.to(device) for k, v in encoded.items()}

    with torch.no_grad():
        outputs = bert_embedding_model(**encoded)

    last_hidden = outputs.last_hidden_state
    attention_mask = encoded['attention_mask'].unsqueeze(-1)
    masked = last_hidden * attention_mask
    summed = masked.sum(dim=1)
    counts = attention_mask.sum(dim=1).clamp(min=1e-9)
    pooled = (summed / counts).cpu().numpy()
    return pooled


# =====================
# Load Models
# =====================
log_reg = safe_joblib_load('log_reg.joblib', required=False)
rf = safe_joblib_load('rf.joblib', required=False)
svm = safe_joblib_load('svm.joblib', required=False)
xgb = safe_joblib_load('xgb.joblib', required=False)
gb = safe_joblib_load('gb.joblib', required=False)
voting_clf = safe_joblib_load('voting_clf.joblib', required=False)


# =====================
# Feature Extraction Dependencies
# =====================
from textblob import TextBlob
from nltk.corpus import stopwords
from nltk.tokenize import sent_tokenize
import nltk
import re
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)

def extract_advanced_features(text):
    if text is None or text == '':
        return {
            'sentiment_polarity': 0,
            'sentiment_subjectivity': 0,
            'num_sentences': 0,
            'avg_word_length': 0,
            'unique_word_ratio': 0,
            'stopword_ratio': 0,
            'uppercase_ratio': 0,
            'digit_ratio': 0,
            'special_char_ratio': 0,
            'avg_sentence_length': 0,
            'long_word_ratio': 0,
            'question_count': 0,
            'exclamation_count': 0,
            'comma_ratio': 0,
            'semicolon_ratio': 0,
            'word_diversity': 0
        }
    blob = TextBlob(str(text))
    words = text.split()
    num_words = len(words)
    unique_words = len(set(words))
    stop_words = set(stopwords.words('english'))
    stopword_count = sum(1 for word in words if word.lower() in stop_words)
    num_uppercase = sum(1 for c in text if c.isupper())
    num_digits = sum(1 for c in text if c.isdigit())
    num_special = sum(1 for c in text if not c.isalnum() and not c.isspace())
    sentences = sent_tokenize(text)
    num_sentences = len(sentences)
    word_lengths = [len(word) for word in words]
    long_words = sum(1 for length in word_lengths if length > 6)
    comma_count = text.count(',')
    semicolon_count = text.count(';')
    return {
        'sentiment_polarity': blob.sentiment.polarity,
        'sentiment_subjectivity': blob.sentiment.subjectivity,
        'num_sentences': num_sentences,
        'avg_word_length': np.mean(word_lengths) if word_lengths else 0,
        'unique_word_ratio': unique_words / num_words if num_words > 0 else 0,
        'stopword_ratio': stopword_count / num_words if num_words > 0 else 0,
        'uppercase_ratio': num_uppercase / len(text) if len(text) > 0 else 0,
        'digit_ratio': num_digits / len(text) if len(text) > 0 else 0,
        'special_char_ratio': num_special / len(text) if len(text) > 0 else 0,
        'avg_sentence_length': num_words / num_sentences if num_sentences > 0 else 0,
        'long_word_ratio': long_words / num_words if num_words > 0 else 0,
        'question_count': text.count('?'),
        'exclamation_count': text.count('!'),
        'comma_ratio': comma_count / num_words if num_words > 0 else 0,
        'semicolon_ratio': semicolon_count / num_words if num_words > 0 else 0,
        'word_diversity': unique_words / np.sqrt(num_words) if num_words > 0 else 0
    }

def prepare_input_for_prediction(user_text):
    input_features = extract_advanced_features(user_text)
    input_selected_numeric = np.zeros((1, len(selected_feature_names)))
    for idx, feat_name in enumerate(selected_feature_names):
        if feat_name in input_features:
            input_selected_numeric[0, idx] = input_features[feat_name]

    bert_vec = get_bert_embedding(user_text)
    if bert_vec is None:
        raise RuntimeError(
            f"BERT embedding unavailable: {bert_embedder_error or 'no embedding model loaded.'}"
        )

    input_combined = np.hstack([input_selected_numeric, bert_vec])
    expected_features = scaler.n_features_in_
    current_features = input_combined.shape[1]
    if current_features < expected_features:
        padding = np.zeros((1, expected_features - current_features))
        input_combined = np.hstack([input_combined, padding])
    elif current_features > expected_features:
        input_combined = input_combined[:, :expected_features]
    input_scaled = scaler.transform(input_combined)
    return input_scaled

def predict_single_text(user_text, model_name=best_model_name):
    input_scaled = prepare_input_for_prediction(user_text)
    if model_name == 'Logistic Regression':
        confidence = log_reg.predict_proba(input_scaled)[0]
        prediction = log_reg.predict(input_scaled)[0]
    elif model_name == 'Random Forest':
        confidence = rf.predict_proba(input_scaled)[0]
        prediction = rf.predict(input_scaled)[0]
    elif model_name == 'SVM':
        confidence = svm.predict_proba(input_scaled)[0]
        prediction = svm.predict(input_scaled)[0]
    elif model_name == 'XGBoost':
        confidence = xgb.predict_proba(input_scaled)[0]
        prediction = xgb.predict(input_scaled)[0]
    elif model_name == 'Gradient Boosting':
        confidence = gb.predict_proba(input_scaled)[0]
        prediction = gb.predict(input_scaled)[0]
    elif model_name == 'Traditional Ensemble':
        confidence = voting_clf.predict_proba(input_scaled)[0]
        prediction = voting_clf.predict(input_scaled)[0]
    elif model_name == 'ANN':
        if not ann_available or ann_model is None:
            return {'error': 'ANN model is unavailable in this environment.'}
        pred_prob = ann_model.predict(input_scaled, verbose=0)[0][0]
        prediction = 1 if pred_prob > 0.5 else 0
        confidence = [1 - pred_prob, pred_prob]
    elif model_name == 'Transformer (BERT)':
        ensure_transformer_backend(force_reload=False)
        if transformer_model is None or tokenizer is None:
            return {'error': f"Transformer model is unavailable. {transformer_error or ''}".strip()}
        inputs = tokenizer(user_text, return_tensors='pt', padding=True, truncation=True, max_length=256)
        with torch.no_grad():
            outputs = transformer_model(**inputs)
        logits = outputs.logits[0]
        # If we detect meta logits, attempt to reload from hub and retry once.
        if getattr(logits, 'device', None) is not None and logits.device.type == 'meta':
            reloaded = reload_transformer_fallback(force_hub=True)
            if not reloaded:
                return {'error': 'Transformer logits are on meta device. Model checkpoint appears incomplete or not fully materialized.'}
            # retry once
            inputs = tokenizer(user_text, return_tensors='pt', padding=True, truncation=True, max_length=256)
            with torch.no_grad():
                outputs = transformer_model(**inputs)
            logits = outputs.logits[0]
            if getattr(logits, 'device', None) is not None and logits.device.type == 'meta':
                return {'error': 'Transformer logits are on meta device after reload attempt.'}
        pred_prob = torch.nn.functional.softmax(logits, dim=-1).detach().cpu().numpy()
        prediction = int(np.argmax(pred_prob))
        confidence = pred_prob
    elif model_name == 'Hybrid Ensemble':
        ensure_transformer_backend(force_reload=False)
        if transformer_model is None or tokenizer is None:
            return {'error': f"Transformer model is unavailable. {transformer_error or ''}".strip()}
        # Get probabilities from all models
        inputs = tokenizer(user_text, return_tensors='pt', padding=True, truncation=True, max_length=256)
        with torch.no_grad():
            outputs = transformer_model(**inputs)
        # Fix for meta tensor error
        logits_tensor = outputs.logits[0]
        if getattr(logits_tensor, 'device', None) is not None and logits_tensor.device.type == 'meta':
            reloaded = reload_transformer_fallback(force_hub=True)
            if not reloaded:
                return {'error': 'Transformer logits are on meta device. Model may not be loaded correctly.'}
            inputs = tokenizer(user_text, return_tensors='pt', padding=True, truncation=True, max_length=256)
            with torch.no_grad():
                outputs = transformer_model(**inputs)
            logits_tensor = outputs.logits[0]
            if getattr(logits_tensor, 'device', None) is not None and logits_tensor.device.type == 'meta':
                return {'error': 'Transformer logits are on meta device after reload attempt.'}
        transformer_logits = logits_tensor.detach().cpu() if logits_tensor.device.type != 'cpu' else logits_tensor.detach()
        transformer_prob = torch.nn.functional.softmax(transformer_logits, dim=-1).numpy()[1]
        rf_prob = rf.predict_proba(input_scaled)[0][1]
        xgb_prob = xgb.predict_proba(input_scaled)[0][1]
        gb_prob = gb.predict_proba(input_scaled)[0][1]
        voting_prob = voting_clf.predict_proba(input_scaled)[0][1]
        lr_prob = log_reg.predict_proba(input_scaled)[0][1]
        # Weighted average (same as notebook)
        hybrid_prob = (
            0.4 * transformer_prob +
            0.15 * rf_prob +
            0.15 * xgb_prob +
            0.10 * gb_prob +
            0.10 * voting_prob +
            0.10 * lr_prob
        )
        prediction = 1 if hybrid_prob > 0.5 else 0
        confidence = [1 - hybrid_prob, hybrid_prob]
    elif model_name in ('LSTM', 'Bi-LSTM', 'GRU'):
        model_file_map = {
            'LSTM': 'lstm_model.h5',
            'Bi-LSTM': 'bilstm_model.h5',
            'GRU': 'gru_model.h5',
        }
        model_path = model_file_map[model_name]
        sequential_model = load_sequential_model(model_path)
        input_seq = reshape_for_sequential_model(input_scaled, sequential_model)
        pred_prob = sequential_model.predict(input_seq, verbose=0)[0][0]
        prediction = 1 if pred_prob > 0.5 else 0
        confidence = [1 - pred_prob, pred_prob]
    elif model_name == 'Sequential Ensemble':
        # Get probabilities from sequential models
        lstm_model = load_sequential_model('lstm_model.h5')
        bilstm_model = load_sequential_model('bilstm_model.h5')
        gru_model = load_sequential_model('gru_model.h5')
        # Reshape to the same time-step layout used during notebook training
        input_seq = reshape_for_sequential_model(input_scaled, lstm_model)
        lstm_prob = lstm_model.predict(input_seq, verbose=0)[0][0]
        bilstm_prob = bilstm_model.predict(input_seq, verbose=0)[0][0]
        gru_prob = gru_model.predict(input_seq, verbose=0)[0][0]
        seq_ensemble_prob = 0.33 * lstm_prob + 0.33 * bilstm_prob + 0.34 * gru_prob
        prediction = 1 if seq_ensemble_prob > 0.5 else 0
        confidence = [1 - seq_ensemble_prob, seq_ensemble_prob]
    else:
        return {'error': f'Model {model_name} not available in web demo'}
    label_name = 'AI-Generated' if prediction == 1 else 'Human-Written'
    return {
        'prediction': label_name,
        'confidence_human': float(confidence[0]),
        'confidence_ai': float(confidence[1]),
        'model_used': model_name,
        'accuracy': float(results_df.loc[model_name, 'Accuracy']),
    }


# =====================
# Streamlit UI
# =====================
st.set_page_config(
    page_title="AI vs Human Text Classifier",
    layout="wide",
    page_icon="🤖"
)

st.markdown(
    """
    <div style='margin:0 0 1.25rem 0; padding:1.25rem 1.35rem; border-radius:24px; background:linear-gradient(135deg, rgba(35,41,70,0.94) 0%, rgba(22,22,26,0.96) 100%); border:1px solid rgba(166,227,233,0.28); box-shadow:0 16px 38px rgba(0,0,0,0.22);'>
        <div style='display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:1rem;'>
            <div>
                <div style='letter-spacing:0.18em; text-transform:uppercase; color:#a6e3e9; font-size:0.8em; margin-bottom:0.35rem;'>AI vs Human Demo</div>
                <h2 style='margin:0; color:#eebbc3; font-family:Quicksand,sans-serif;'>See the proof behind the score</h2>
                <div style='margin-top:0.4rem; color:#b8c1ec; font-size:1.02em;'>
                    Explore sentence-by-sentence analysis, confidence scores, and the exact patterns that trigger AI flags.
                </div>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# --- Aesthetic Sidebar ---
with st.sidebar:
    st.markdown(
        f"""
        <div style='background: linear-gradient(135deg, #232946 0%, #16161a 100%); border-radius: 20px; padding: 2em 1.2em 1.2em 1.2em; box-shadow: 0 2px 16px #23294655;'>
            <img src='https://img.icons8.com/color/96/brain.png' width='80' style='display:block; margin:auto; filter: drop-shadow(0 2px 8px #232946);'>
            <h2 style='color:#eebbc3; margin-bottom:0.2em; text-align:center; font-family: "Quicksand", sans-serif;'>AI vs Human</h2>
            <h4 style='color:#a6e3e9; margin-top:0; text-align:center; font-family: "Quicksand", sans-serif;'>Text Classifier</h4>
            <div style='font-size:1.1em; margin-top:1em; color:#b8c1ec; font-family: "Quicksand", sans-serif;'>
                <b>How to use:</b><br>
                <ol style='margin-left:-1em;'>
                    <li>Paste or type your text below</li>
                    <li>Click <b>Classify</b></li>
                    <li>See the magic! ✨</li>
                </ol>
            </div>
            <hr style='margin:1em 0; border: 1px solid #eebbc3; opacity:0.3;'>
            <div style='color:#eebbc3; font-size:0.98em; text-align:center;'>
                <b>Best Model:</b> <span style='color:#a6e3e9;'>{best_model_name}</span><br>
                <b>Try creative, long, or technical text for best results!</b>
            </div>
            <div style='margin-top:1em; text-align:center;'>
                <span style='background:#232946; color:#eebbc3; border-radius:12px; padding:0.3em 1em; font-weight:bold; font-family: "Quicksand", sans-serif;'>You can choose any model below</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Quicksand:wght@500&display=swap');
.main .block-container {
    padding-top: 2.5rem;
    background: linear-gradient(120deg, #16161a 60%, #232946 100%);
    font-family: 'Quicksand', sans-serif;
}
.stTextArea textarea {
    font-size: 1.13em;
    min-height: 180px;
    background: linear-gradient(90deg, #232946 60%, #16161a 100%);
    color: #eebbc3;
    border-radius: 14px;
    border: 2px solid #a6e3e9;
    box-shadow: 0 2px 8px #23294633;
    font-family: 'Quicksand', sans-serif;
}
.result-box {
    background: linear-gradient(90deg, #232946 60%, #16161a 100%);
    border-radius: 22px;
    padding: 2.2em 1.4em;
    margin-top: 2em;
    border: 2.5px solid #a6e3e9;
    box-shadow: 0 4px 18px #a6e3e922;
    animation: fadeIn 1.2s;
    font-family: 'Quicksand', sans-serif;
    color: #eebbc3;
}
.ai-label {color: #eebbc3; font-weight: bold; font-size:1.2em; font-family: 'Quicksand', sans-serif;}
.human-label {color: #a6e3e9; font-weight: bold; font-size:1.2em; font-family: 'Quicksand', sans-serif;}
.stButton>button {
    background: linear-gradient(90deg, #a6e3e9 0%, #232946 100%);
    color: #232946;
    border: none;
    border-radius: 14px;
    font-weight: bold;
    font-size: 1.1em;
    box-shadow: 0 2px 8px #a6e3e922;
    transition: 0.2s;
    font-family: 'Quicksand', sans-serif;
}
.stButton>button:hover {
    background: linear-gradient(90deg, #232946 0%, #a6e3e9 100%);
    color: #eebbc3;
    box-shadow: 0 4px 16px #a6e3e944;
}
@keyframes fadeIn {
  from { opacity: 0; transform: translateY(30px); }
  to { opacity: 1; transform: translateY(0); }
}
</style>
""", unsafe_allow_html=True)



# --- Aesthetic Header ---
st.markdown("""
<div style='display:flex; align-items:center; gap:1em;'>
    <img src='https://img.icons8.com/color/96/robot-2.png' width='56' style='margin-bottom:0.2em; box-shadow:0 2px 12px #f4978e44; border-radius:16px;'>
    <h1 style='display:inline; color:#a084ca; margin-bottom:0; font-family: "Quicksand", sans-serif;'>AI vs Human Text Classifier</h1>
</div>
<div style='font-size:1.15em; color:#f4978e; margin-bottom:1.2em; font-family: "Quicksand", sans-serif;'>
Paste or type a text sample below to see if it's <span class='ai-label'>AI-generated</span> or <span class='human-label'>Human-written</span>!
</div>
""", unsafe_allow_html=True)

user_text = st.text_area(
    "Enter text to classify:",
    height=180,
    placeholder="Paste or type your text here...",
    help="Try pasting a paragraph, essay, or technical text for best results!"
)

word_count = len(re.findall(r"\b\w+\b", user_text))
char_count = len(user_text)
sentence_count = len(re.findall(r"[.!?]+", user_text))
read_time_minutes = int(np.ceil(word_count / 200)) if word_count > 0 else 0

stats_cols = st.columns(4)
stats_cols[0].metric("Words", word_count)
stats_cols[1].metric("Characters", char_count)
stats_cols[2].metric("Sentences", sentence_count)
stats_cols[3].metric("Read Time", f"{read_time_minutes} min" if read_time_minutes else "0 min")

transformer_available = transformer_model is not None and tokenizer is not None

available_models = []
if log_reg is not None:
    available_models.append('Logistic Regression')
if rf is not None:
    available_models.append('Random Forest')
if svm is not None:
    available_models.append('SVM')
if xgb is not None:
    available_models.append('XGBoost')
if gb is not None:
    available_models.append('Gradient Boosting')
if voting_clf is not None:
    available_models.append('Traditional Ensemble')
if ann_available:
    available_models.append('ANN')
if transformer_available:
    available_models.append('Transformer (BERT)')
if keras_backend_available:
    available_models.extend(['LSTM', 'Bi-LSTM', 'GRU', 'Sequential Ensemble'])
if transformer_available:
    available_models.append('Hybrid Ensemble')

if not available_models:
    available_models = ['Transformer (BERT)'] if transformer_available else []

if 'selected_model' not in st.session_state or st.session_state.selected_model not in available_models:
    st.session_state.selected_model = best_model_name if best_model_name in available_models else available_models[0]

selected_model = st.selectbox(
    "Choose model:",
    options=available_models,
    key='selected_model',
    help="Select which trained model to use for this prediction."
)

if selected_model in ('Transformer (BERT)', 'Hybrid Ensemble') and not transformer_available:
    ensure_transformer_backend(force_reload=True)
    transformer_available = transformer_model is not None and tokenizer is not None

if selected_model in ('Transformer (BERT)', 'Hybrid Ensemble'):
    if not transformer_available:
        st.caption(
            f"Transformer backend is not loaded. {transformer_error or 'Selecting Transformer will show an unavailable message.'}"
        )

compare_mode = st.toggle(
    "Compare two models side by side",
    value=False,
    help="Enable this to run two models on the same text and compare outputs."
)

default_compare_models = [selected_model]
if selected_model != 'Random Forest' and 'Random Forest' in available_models:
    default_compare_models.append('Random Forest')
elif len(available_models) > 1:
    default_compare_models.append(available_models[1])

compare_models = []
if compare_mode:
    compare_models = st.multiselect(
        "Select exactly 2 models:",
        options=available_models,
        default=default_compare_models[:2],
        max_selections=2,
        help="Pick two models to compare prediction, confidence, and certainty."
    )



# --- Aesthetic Button Layout ---
col1, col2 = st.columns([1, 2])
with col1:
    classify_btn = st.button("Classify", use_container_width=True, help="Click to classify your text!")
with col2:
    st.write("")

# --- Aesthetic Result Display ---

if classify_btn:
    if not user_text.strip():
        st.warning("Please enter some text.")
    else:
        models_to_run = compare_models if compare_mode else [selected_model]
        if compare_mode and len(models_to_run) != 2:
            st.warning("Please select exactly 2 models for comparison mode.")
        else:
            run_results = []
            for model_choice in models_to_run:
                model_result = predict_single_text(user_text, model_name=model_choice)
                if 'error' in model_result:
                    st.error(f"{model_choice}: {model_result['error']}")
                else:
                    run_results.append(model_result)

            if run_results:
                render_cols = st.columns(len(run_results)) if len(run_results) > 1 else [st.container()]
                for col, result in zip(render_cols, run_results):
                    with col:
                        pred = result['prediction']
                        if pred == 'AI-Generated':
                            emoji = "🤖"
                            color = "#f4978e"
                            bg = "linear-gradient(90deg, #fff6e9 0%, #f9e7e7 100%)"
                        else:
                            emoji = "🧑‍💻"
                            color = "#a084ca"
                            bg = "linear-gradient(90deg, #e7f9f3 0%, #fff6e9 100%)"

                        st.markdown(f"""
                            <div class='result-box' style='border-left: 10px solid {color}; background: {bg};'>
                                <h2 style='margin-top:0; color:{color}; font-family:Quicksand,sans-serif;'>{emoji} {pred}</h2>
                                <b>Model Used:</b> <span style='color:#f4978e'>{result['model_used']}</span><br>
                                <b>Model Accuracy:</b> <span style='color:#a084ca'>{result['accuracy']:.3f}</span>
                                {build_confidence_bar_html(result['confidence_human'], result['confidence_ai'])}
                            </div>
                        """, unsafe_allow_html=True)

                        confidence_gap = abs(float(result['confidence_human']) - float(result['confidence_ai']))
                        certainty = "High" if confidence_gap >= 0.25 else "Moderate" if confidence_gap >= 0.12 else "Low"
                        if certainty == "High":
                            trust_color = "#2dd4bf"
                            trust_bg = "rgba(45,212,191,0.12)"
                        elif certainty == "Moderate":
                            trust_color = "#f59e0b"
                            trust_bg = "rgba(245,158,11,0.14)"
                        else:
                            trust_color = "#f43f5e"
                            trust_bg = "rgba(244,63,94,0.14)"

                        st.markdown(
                            f"<div style='margin-top:0.35rem; margin-bottom:0.55rem; display:inline-flex; align-items:center; gap:0.5rem; padding:0.35rem 0.7rem; border-radius:999px; border:1px solid {trust_color}; color:{trust_color}; background:{trust_bg}; font-weight:700;'>"
                            f"Trust indicator: {certainty}"
                            f"</div>",
                            unsafe_allow_html=True,
                        )
                        confidence_cols = st.columns(3)
                        confidence_cols[0].metric("Human", f"{result['confidence_human'] * 100:.1f}%")
                        confidence_cols[1].metric("AI", f"{result['confidence_ai'] * 100:.1f}%")
                        confidence_cols[2].metric("Certainty", certainty, f"Gap {confidence_gap * 100:.1f}%")

                        if confidence_gap < 0.12:
                            st.warning(
                                "Low confidence gap: this prediction is close. Treat it as uncertain and consider checking with another model."
                            )

                        predicted_side = "AI-generated" if pred == 'AI-Generated' else "human-written"
                        with st.expander("Why this prediction"):
                            st.write(
                                f"The model predicts this text is **{predicted_side}** with **{certainty.lower()} certainty**. "
                                f"It assigned **{result['confidence_ai'] * 100:.1f}%** to AI and **{result['confidence_human'] * 100:.1f}%** to Human. "
                                f"The confidence gap is **{confidence_gap * 100:.1f}%**, so the decision strength is rated **{certainty}**."
                            )



# --- Aesthetic Footer ---
st.markdown("""
<hr style='margin-top:2.5em; border: 2px solid #f4978e;'>
<div style='text-align:center; color:#a084ca; font-size:1.05em; margin-top:1em; font-family:Quicksand,sans-serif;'>
<b>AI vs Human Text Classifier Demo</b> &nbsp;|&nbsp; <span style='color:#f4978e;'>Powered by Streamlit</span> &nbsp;|&nbsp; <span style='color:#a084ca;'>2026</span>
</div>
""", unsafe_allow_html=True)
