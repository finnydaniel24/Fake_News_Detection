# -*- coding: utf-8 -*-
"""
Compatibility-safe prediction script for Fake News Detection.

If your saved model (final_model.sav) was created with an old sklearn
version, this script will attempt to unpickle it with compatibility
remapping, then save a modern joblib file final_model_fixed.pkl.
"""

import os
import sys
import pickle
import joblib

# ---------- Compatibility unpickler ----------
class SklearnCompatUnpickler(pickle.Unpickler):
    """
    Custom Unpickler that remaps old sklearn module paths to new ones.
    Add more remaps here if other ModuleNotFoundError errors appear.
    """
    def find_class(self, module, name):
        # remap very old sklearn module paths to modern ones
        if module == 'sklearn.linear_model.logistic':
            module = 'sklearn.linear_model._logistic'
        # Add additional remaps below if needed in future:
        # if module == 'sklearn.something.old':
        #     module = 'sklearn.something.new'
        return super().find_class(module, name)

def load_legacy_pickle(path):
    """Load a legacy pickle using the compatibility unpickler."""
    with open(path, 'rb') as f:
        return SklearnCompatUnpickler(f).load()

# ---------- Model loading logic ----------
def load_model_auto():
    """
    Attempts to load model in this order:
     1) 'final_model_fixed.pkl' via joblib (preferred)
     2) 'final_model.sav' via joblib (works if it was saved with joblib)
     3) Try legacy pickle remap on 'final_model.sav', then save fixed file
    Returns loaded model (or raises exception if none succeed).
    """
    fixed_name = 'final_model_fixed.pkl'
    legacy_name = 'final_model.sav'

    # 1) Try fixed joblib model
    if os.path.exists(fixed_name):
        print(f"Loading model from {fixed_name} ...")
        return joblib.load(fixed_name)

    # 2) Try joblib load of the legacy file (joblib can often load older pickles)
    if os.path.exists(legacy_name):
        try:
            print(f"Attempting to load model from {legacy_name} with joblib ...")
            model = joblib.load(legacy_name)
            # Save a modern copy for next time
            print(f"Loaded OK. Saving modern copy to {fixed_name} ...")
            joblib.dump(model, fixed_name)
            return model
        except Exception as e_joblib:
            print("joblib.load failed on final_model.sav:", repr(e_joblib))

            # 3) Try the compatibility unpickler fallback
            try:
                print("Attempting legacy unpickle with compatibility remap...")
                model = load_legacy_pickle(legacy_name)
                print("Legacy model loaded. Saving modern copy to", fixed_name)
                joblib.dump(model, fixed_name)
                return model
            except Exception as e_legacy:
                # Re-raise a helpful message
                raise RuntimeError(
                    "Failed to load legacy model file with joblib and compatibility unpickler. "
                    f"joblib error: {repr(e_joblib)}; legacy unpickle error: {repr(e_legacy)}"
                ) from e_legacy

    # If no file found
    raise FileNotFoundError(
        "No model file found. Place 'final_model.sav' in this folder or 'final_model_fixed.pkl'."
    )

# ---------- Prediction function ----------
def detecting_fake_news(text):
    # Load model (cached for the life of the process)
    global _LOADED_MODEL
    if '_LOADED_MODEL' not in globals():
        _LOADED_MODEL = load_model_auto()
    model = _LOADED_MODEL

    # The original pipeline expected raw text passed as a list
    try:
        prediction = model.predict([text])
        # Some models/pipelines may not implement predict_proba; handle gracefully
        prob = None
        if hasattr(model, 'predict_proba'):
            try:
                probs = model.predict_proba([text])
                # Attempt to show probability for the 'True' class (commonly class 1)
                # If label order is unknown, show the full vector
                prob = probs[0]
            except Exception:
                prob = None
        # Print results
        print("\nResult:")
        print("--------")
        print("Input text:", text)
        print("Predicted label:", prediction[0])
        if prob is not None:
            # If binary and length == 2, show prob of class 1
            if isinstance(prob, (list, tuple)) or hasattr(prob, '__len__'):
                try:
                    if len(prob) == 2:
                        print("Probability (class=1):", float(prob[1]))
                        print("Probability vector:", [float(x) for x in prob])
                    else:
                        print("Probability vector:", [float(x) for x in prob])
                except Exception:
                    print("Probability:", prob)
            else:
                print("Probability:", prob)
        else:
            print("Probability: not available (model has no predict_proba)")
    except Exception as e:
        print("Error during prediction:", repr(e))
        raise

# ---------- Main ----------
if __name__ == '__main__':
    text = input("Please enter the news text you want to verify: ")
    print("You entered:", text)
    try:
        detecting_fake_news(text)
    except Exception as e:
        print("\nFailed to run prediction. Error details:")
        print(repr(e))
        print("\nIf this is an unpickling error related to sklearn versions,")
        print("you can either:")
        print("  1) Retrain the model in this environment and save with joblib, or")
        print("  2) Paste the full traceback here and I'll help diagnose further.")
        sys.exit(1)
