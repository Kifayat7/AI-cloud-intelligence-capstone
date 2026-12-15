"""Cloud Integration: honest status of every Huawei Cloud adapter (all disabled by default)."""
import pandas as pd
import streamlit as st

from cloud import base
from cloud.hilens import HiLensAdapter
from cloud.huawei_nlp import HuaweiNLPAdapter
from cloud.huawei_ocr import HuaweiOCRAdapter
from cloud.huawei_vision import HuaweiVisionAdapter
from cloud.modelarts import ARCHITECTURE_DOT, TRAINING_SCRIPT_TEMPLATE, WORKFLOW, ModelArtsAdapter, build_package
from cloud.obs import OBSAdapter
from config.settings import IMAGE_EXTENSIONS
from ui.theme import html, show_tag, tag
from utils.validators import validate_upload

ADAPTERS = [OBSAdapter, HuaweiOCRAdapter, HuaweiNLPAdapter, HuaweiVisionAdapter, ModelArtsAdapter, HiLensAdapter]


def render() -> None:
    st.subheader("☁️ Cloud Integration")
    cfg = base.load_config()
    adapters = [A(cfg) for A in ADAPTERS]

    if not cfg.enabled:
        st.info("Huawei Cloud integrations are **disabled** (the default). Every feature in this app runs locally at $0.")
    elif not cfg.has_credentials:
        st.warning("Integrations are enabled but credentials are incomplete. Values are never displayed.")
    else:
        st.success("Integrations are enabled and credentials are present (values are never displayed). "
                   "Services below are NOT connected until a connection test succeeds.")

    st.markdown("#### What each label means")
    html(" ".join([tag("local"), tag("int"), tag("sim"), tag("dep")]))
    st.markdown("- **Local AI**: really works inside this app.\n"
                "- **Huawei integration point**: code or documentation exists, disabled until you configure and test it.\n"
                "- **Simulated demonstration**: illustrates a concept, no real service involved.\n"
                "- **Optional deployment**: a step you can do yourself, not required.")

    st.markdown("#### Service status")
    rows = []
    for a in adapters:
        rows.append({"Service": a.service, "Status": a.status(),
                     "Billable if used": "Yes" if a.billable else "No", "SDK / install": a.sdk_install or "n/a"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.caption("A service shows **Connected** only after a real call succeeded in this running app. "
               "OCR, NLP and Vision adapters are never called automatically.")

    st.markdown("#### Architecture")
    show_tag("int")
    st.graphviz_chart(ARCHITECTURE_DOT)

    _service_panel(adapters)

    st.markdown("#### ModelArts workflow (documentation, not executed)")
    show_tag("int")
    st.caption("The cloud equivalent of the Training, Evaluation and AutoML pages. Nothing here contacts ModelArts.")
    for item in WORKFLOW:
        with st.expander(item["step"]):
            st.markdown(f"**Local equivalent in this project:** `{item['local']}`")
            st.markdown(f"**In Huawei Cloud:** {item['cloud']}")
            st.caption(f"⚠️ {item['note']}")
    st.markdown("**Ready-to-upload package** (works offline, uploads nothing):")
    d1, d2, _ = st.columns([1.2, 1.2, 2])
    d1.download_button("⬇️ ModelArts package (.zip)", data=build_package(), file_name="modelarts_package.zip",
                       mime="application/zip", use_container_width=True,
                       help="Dataset CSVs, a training script and upload instructions, laid out like an OBS bucket.")
    d2.download_button("⬇️ Training script only", data=TRAINING_SCRIPT_TEMPLATE.encode("utf-8"),
                       file_name="modelarts_train_template.py", mime="text/x-python", use_container_width=True)
    st.caption("The script was run locally to check it works. It has not been run on ModelArts.")

    with st.expander("How to enable Huawei integrations safely (optional)"):
        st.markdown(
            "1. Create an access key (AK/SK) with the **minimum** permissions in the Huawei Cloud IAM console.\n"
            "2. Locally: copy `.env.example` to `.env` and fill in the values. `.env` is git-ignored.\n"
            "3. On Streamlit Community Cloud: put the values in the app's **Secrets** settings, never in the repository.\n"
            "4. Set `ENABLE_HUAWEI_CLOUD=true` and install the SDK shown in the table.\n"
            "5. **Do not add real credentials to a public deployment**: anyone who can open the app could trigger "
            "requests on your account.\n"
            "6. Check pricing, free quotas and regional availability for each service before using it."
        )


def _service_panel(adapters) -> None:
    """Real calls to Huawei Cloud. Only available when enabled, configured and the SDK is installed."""
    by_name = {a.service: a for a in adapters}
    st.markdown("#### Try the services")
    st.caption("These buttons make a **real request** to Huawei Cloud with your own credentials. They appear only when "
               "integrations are enabled, credentials are set, the SDK is installed and the region is supported. "
               "A service is shown as connected only after its request succeeds.")
    any_ready = False
    for name in ("OBS", "OCR", "NLP", "Vision"):
        a = by_name[name]
        ready = a.can_test()
        any_ready |= ready
        c1, c2, c3 = st.columns([1.2, 2.2, 1.6])
        c1.markdown(f"**{name}**")
        if not ready:
            c2.caption(f"Not available: {a.status()}")
            continue
        ok_box = True
        if a.billable and name != "OBS":
            ok_box = c2.checkbox("I understand this request may be billed", key=f"bill_{name}")
        else:
            c2.caption("Read-only request.")
        if c3.button(f"Test {name}", key=f"test_{name}", disabled=not ok_box):
            ok, msg = a.test_connection()
            (st.success if ok else st.error)(msg)
    if not any_ready:
        st.info("No service is ready to test. To enable one, follow the safe-setup steps at the bottom of this page.")
        return

    ocr_a, obs_a = by_name["OCR"], by_name["OBS"]
    if ocr_a.can_test():
        st.markdown("**Run Huawei OCR on an image** (billable)")
        up = st.file_uploader("Image (JPG or PNG)", type=["png", "jpg", "jpeg"], key="cloud_ocr_up")
        agree = st.checkbox("I understand this request may be billed", key="bill_ocr_run")
        if up is not None and st.button("Run Huawei OCR", disabled=not agree, key="run_hocr"):
            data = up.getvalue()
            check = validate_upload(up.name, data, allowed=IMAGE_EXTENSIONS)
            if not check.ok:
                st.error(f"❌ {check.message}")
            else:
                try:
                    result = ocr_a.recognize_text(data)
                except Exception as exc:
                    st.error(f"❌ Huawei OCR failed ({getattr(exc, 'error_msg', '') or type(exc).__name__}).")
                else:
                    st.text_area("Text read by Huawei OCR", result["text"], height=200)
    if obs_a.can_test():
        st.markdown("**Upload the ModelArts package to OBS** (storage may be billed)")
        bucket = st.text_input("Bucket name (must already exist)", key="obs_bucket")
        agree = st.checkbox("I understand storage and requests may be billed", key="bill_obs_up")
        if st.button("Upload package to OBS", disabled=not (agree and bucket.strip()), key="obs_upload"):
            try:
                uri = obs_a.upload_bytes(bucket.strip(), "modelarts/modelarts_package.zip", build_package())
            except Exception as exc:
                st.error(f"❌ Upload failed ({type(exc).__name__}). Check the bucket name, region and permissions.")
            else:
                st.success(f"Uploaded to {uri}")
