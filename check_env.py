mods = ['numpy','pandas','sklearn','tensorflow','keras','torch','transformers','spacy','nltk','xgboost','scipy','seaborn','matplotlib','datasets','torchvision','boruta','wordcloud','textblob','textstat','language_tool_python','nlpaug','joblib','streamlit','ipykernel','notebook']

import importlib

for m in mods:
    try:
        mod = importlib.import_module(m)
        v = getattr(mod, '__version__', None)
        # Some packages expose version differently
        if v is None:
            v = getattr(mod, 'version', None) or getattr(mod, '__version__', 'unknown')
        print(f"{m}: {v}")
    except Exception as e:
        print(f"{m}: MISSING ({type(e).__name__})")
