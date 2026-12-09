"""
Stage 5 tests - run every Streamlit page headlessly and check for exceptions.
    .venv/bin/python tests/test_app.py
"""
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from streamlit.testing.v1 import AppTest

PAGES = ["pages/0_Home.py", "pages/1_Prediction.py", "pages/2_Explainable_AI.py",
         "pages/3_Model_Performance.py", "pages/4_Dataset_Exploration.py"]
TIMEOUT = 180


def new_app():
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=TIMEOUT)


def assert_clean(at, where):
    assert not at.exception, f"{where}: {[e.value for e in at.exception]}"
    errors = [e.value for e in at.error]
    assert not errors, f"{where}: st.error shown: {errors}"


def test_every_page_renders():
    for page in PAGES:
        at = new_app().run()
        at.switch_page(page).run()
        assert_clean(at, page)
        print(f"   rendered {page}")


def test_home_numbers_come_from_metrics():
    import json
    m = json.load(open(ROOT / "models/metrics.json"))
    at = new_app().run()
    html = " ".join(md.value for md in at.markdown)
    assert '<div class="l">Dataset samples</div><div class="v">3,276</div>' in html
    assert f'<div class="l">Best model</div><div class="v">{m["best_model"]}</div>' in html
    auc = m["models"][m["best_model"]]["test"]["roc_auc"]
    assert f'<div class="l">Test ROC-AUC</div><div class="v">{auc:.3f}</div>' in html


def test_prediction_flow_default_values():
    at = new_app().run()
    at.switch_page("pages/1_Prediction.py").run()
    at.button(key="FormSubmitter:prediction_form-🔍 Predict potability").click().run()
    assert_clean(at, "predict")
    md = " ".join(m.value for m in at.markdown)
    assert "The model classifies this sample as" in md
    assert "Pushed towards" in md
    return at


def test_prediction_presets_and_missing():
    at = new_app().run()
    at.switch_page("pages/1_Prediction.py").run()
    for label in ["Example: likely potable", "Example: likely non-potable", "🎲 Random test sample"]:
        next(b for b in at.button if b.label == label).click().run()
        assert_clean(at, label)
        at.button(key="FormSubmitter:prediction_form-🔍 Predict potability").click().run()
        assert_clean(at, label + " predict")
        md = " ".join(m.value for m in at.markdown)
        if label == "Example: likely potable":
            assert "✅ Potable" in md
        if label == "Example: likely non-potable":
            assert "Non-potable" in md
    # mark two measurements as missing
    # inside a form, change the widget and submit in the SAME run (like a real user)
    at.multiselect(key="in_missing").set_value(["Sulfate", "pH"])
    at.button(key="FormSubmitter:prediction_form-🔍 Predict potability").click().run()
    assert_clean(at, "missing")
    assert any("filled with the training median" in w.value for w in at.warning)


def test_too_many_missing_shows_error():
    at = new_app().run()
    at.switch_page("pages/1_Prediction.py").run()
    at.multiselect(key="in_missing").set_value(["pH", "Hardness", "Sulfate", "Turbidity", "Conductivity"])
    at.button(key="FormSubmitter:prediction_form-🔍 Predict potability").click().run()
    assert not at.exception
    assert any("at most" in e.value for e in at.error)


def test_out_of_range_warning():
    at = new_app().run()
    at.switch_page("pages/1_Prediction.py").run()
    at.number_input(key="in_Solids").set_value(150000.0)
    at.button(key="FormSubmitter:prediction_form-🔍 Predict potability").click().run()
    assert_clean(at, "out of range")
    assert any("outside the training data range" in w.value for w in at.warning)


def test_xai_explains_last_prediction():
    at = new_app().run()
    at.switch_page("pages/1_Prediction.py").run()
    at.button(key="FormSubmitter:prediction_form-🔍 Predict potability").click().run()
    at.switch_page("pages/2_Explainable_AI.py").run()
    assert_clean(at, "xai")
    assert any("My last prediction" in o for o in at.radio[0].options)
    at.radio[0].set_value(at.radio[0].options[1]).run()     # test-set sample
    at.slider[0].set_value(42).run()
    assert_clean(at, "xai slider")


def test_widgets_on_other_pages():
    at = new_app().run()
    at.switch_page("pages/4_Dataset_Exploration.py").run()
    for f in ["ph", "Sulfate", "Turbidity"]:
        at.selectbox[0].set_value(f).run()
        assert_clean(at, f"dataset {f}")
    at.switch_page("pages/3_Model_Performance.py").run()
    at.selectbox[0].set_value("Logistic Regression").run()
    assert_clean(at, "performance select")


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS  {t.__name__}")
    print(f"\n{len(tests)}/{len(tests)} tests passed")
