"""ScamShield: message and email spam checker with explanations, link warnings and advice."""
import io
import json
import os

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from scamshield.analyze import scan_email, scan_message
from scamshield.predict import predict_batch

MODELS = {
    "Linear SVM (Calibrated)": {"path": "models/svm_model.pkl", "key": "linear_svm",
                                "note": "Recommended: catches the most spam",
                                "algo": "Linear SVM with class weights",
                                "calibration": "5-fold sigmoid (Platt) scaling"},
    "Multinomial Naive Bayes": {"path": "models/nb_model.pkl", "key": "naive_bayes",
                                "note": "Fewest false alarms, misses more spam",
                                "algo": "Multinomial Naive Bayes (alpha = 1.0)",
                                "calibration": "Not needed (gives probabilities)"},
}

SMS_EXAMPLES = {
    "🚨 Urgent smishing": "URGENT: Your bank account is blocked. Verify now at http://bit.ly/secure-kyc "
                         "or it will be closed. Reply with the OTP.",
    "🎁 Prize lottery": "Congratulations! You have won a £1000 cash prize. Call 08000930705 now to claim your free gift.",
    "💸 Fake tax refund": "Tax refund of $482 is waiting for you. Claim it now at http://irs-refund.xyz/claim before it expires.",
    "🏆 Free competition": "FREE entry in our weekly competition! Text WIN to 80086 now to claim your prize.",
    "💼 Work SMS": "Hi Sarah, can you review the project slides before our 3 PM meeting tomorrow?",
    "💬 Casual chat": "Hey! Are we still on for lunch at 1? I'll grab us a table.",
    "🦷 Appointment": "Reminder: your dentist appointment is tomorrow at 10:30 AM. Reply C to confirm.",
    "🚕 Cab update": "Your cab is arriving in 3 minutes. Driver Raj, white Swift.",
}
EMAIL_EXAMPLES = {
    "🎣 Phishing": {"email_subject": "ACTION REQUIRED: Password expires today",
                   "email_sender": "security-update@micros0ft-portal.com",
                   "email_body": "Your password expires today. Verify your identity at https://auth-verify.xyz/login immediately."},
    "🧾 Fake invoice": {"email_subject": "Payment overdue",
                       "email_sender": "billing.support@gmail.com",
                       "email_body": "Your invoice is overdue. Pay immediately at http://pay-now.top/invoice to avoid penalties."},
    "🎁 Gift card": {"email_subject": "You have won a gift card!",
                    "email_sender": "rewards@free-prizes-claim.top",
                    "email_body": "Congratulations! Claim your free $500 gift card now at http://claim-gift.top/win. Offer expires today."},
    "🏦 Fake bank alert": {"email_subject": "Your account will be suspended",
                          "email_sender": "alerts@secure-bank-verify.xyz",
                          "email_body": "We noticed unusual activity. Verify your account immediately at http://secure-bank-verify.xyz/login to avoid suspension."},
    "💼 Work email": {"email_subject": "Sprint planning agenda",
                     "email_sender": "alex.smith@company.com",
                     "email_body": "Hi team, attached is the agenda for Thursday's planning session at 2 PM."},
    "🍝 Casual email": {"email_subject": "Dinner on Friday?",
                       "email_sender": "sam@family.net",
                       "email_body": "Are you free for dinner on Friday? Let me know what you'd like to eat."},
    "📅 Meeting invite": {"email_subject": "Meeting invite: project review",
                         "email_sender": "priya.nair@company.com",
                         "email_body": "Hi all, I have scheduled the project review for Wednesday at 11 AM. Please let me know if the time does not work."},
}

st.set_page_config(page_title="ScamShield", page_icon="🛡️", layout="wide")
for key in ("sms_text", "email_subject", "email_sender", "email_body"):
    st.session_state.setdefault(key, "")
st.session_state.setdefault("result", None)


def set_fields(values):
    st.session_state.update(values)


@st.cache_resource
def load_model(path):
    return joblib.load(path) if os.path.exists(path) else None


@st.cache_data
def load_metrics():
    for path in ("models/metrics.json", "metrics.json"):
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                return json.load(f)
    return None


def read_table(upload):
    raw = upload.getvalue()
    try:
        content = raw.decode("utf-8")
    except UnicodeDecodeError:
        content = raw.decode("latin-1")
    return pd.read_csv(io.StringIO(content), sep=None, engine="python")


def cutoff_label(t):
    return "Cautious" if t < 0.4 else "Relaxed" if t > 0.6 else "Balanced"


def show_result(r):
    if not r["is_valid"]:
        st.warning(r["error"])
        return
    p = r["spam_probability"]
    cut = r["threshold_used"]
    spam = r["predicted_label"] == "spam"
    color = "#E5484D" if spam else "#30A46C"
    title = "🚨 LIKELY SPAM" if spam else "✅ NO SPAM SIGNS FOUND"

    with st.container(border=True):
        head, badge = st.columns([3, 1])
        head.markdown(f"<h2 style='color:{color};margin:0'>{title}</h2>", unsafe_allow_html=True)
        badge.markdown(
            f"<div style='text-align:right'><span style='border:1px solid {color};color:{color};"
            f"border-radius:999px;padding:4px 14px;font-size:0.85rem'>{r['risk_level'].upper()}</span></div>",
            unsafe_allow_html=True)
        gauge_col, info_col = st.columns([1, 1])
        fig = go.Figure(go.Indicator(
            mode="gauge+number", value=p * 100, number={"suffix": "%"},
            title={"text": "Spam score"},
            gauge={"axis": {"range": [0, 100]}, "bar": {"color": color},
                   "threshold": {"line": {"color": "white", "width": 3}, "thickness": 0.8, "value": cut * 100}}))
        fig.update_layout(height=230, margin=dict(l=20, r=20, t=50, b=0))
        gauge_col.plotly_chart(fig, key="result_gauge")
        gauge_col.caption("The white line is your cutoff.")
        m1, m2 = info_col.columns(2)
        m1.metric("Spam score", f"{p:.1%}")
        m2.metric("Normal score", f"{r['ham_probability']:.1%}")
        m3, m4 = info_col.columns(2)
        m3.metric("Cutoff", f"{cut:.2f}")
        m4.metric("Confidence", f"{r['confidence']:.1%}")
        relation = "at or above" if spam else "below"
        info_col.write(f"The spam score is {relation} your cutoff of {cut:.0%}, so this message "
                       f"is marked **{'spam' if spam else 'not spam'}**.")

    with st.expander("🔍 Why was this flagged?", expanded=spam):
        if r["top_words"]:
            df = pd.DataFrame(r["top_words"], columns=["Word", "Points"])
            df["Points"] = (df["Points"] * 100).round(1)
            chart = px.bar(df.sort_values("Points"), x="Points", y="Word", orientation="h",
                           color_discrete_sequence=[color])
            chart.update_layout(height=60 + 40 * len(df), margin=dict(l=0, r=0, t=10, b=0))
            st.plotly_chart(chart, key="result_words")
            st.caption("How many points of spam score each word adds. Hover over a bar for the value.")
        else:
            st.write("No single word stands out.")

    issues = r["link_issues"]
    with st.expander(f"🔗 Link check ({len(issues)} warning{'s' if len(issues) != 1 else ''})", expanded=bool(issues)):
        if issues:
            for item in issues:
                st.warning(f"`{item['link']}`: {item['issue']}")
            st.caption("Only the link text was checked. No link was opened.")
        else:
            st.write("No risky links found.")

    heur = r.get("email_heuristics")
    if heur:
        with st.expander("✉️ Email warning signs", expanded=bool(heur["risk_signals"])):
            e1, e2, e3 = st.columns(3)
            e1.metric("Links in email", heur["url_count"])
            e2.metric("Urgent words in subject", len(heur["urgency_cues_found"]))
            e3.metric("Sender", "Suspicious" if heur["suspicious_sender_flag"] else "Looks normal")
            for signal in heur["risk_signals"]:
                st.warning(signal)

    with st.expander("🧭 What should I do?", expanded=True):
        for tip in r["advice"]:
            st.write(f"• {tip}")
    st.caption("This is an automatic estimate and can be wrong. New kinds of scams may not be recognised.")


def confusion_figure(cm, title):
    (tn, fp), (fn, tp) = cm
    fig = px.imshow([[tn, fp], [fn, tp]], text_auto=True, title=title,
                    x=["Predicted ham", "Predicted spam"], y=["Actual ham", "Actual spam"],
                    color_continuous_scale="Oranges")
    fig.update_layout(coloraxis_showscale=False, margin=dict(l=0, r=0, t=40, b=0))
    return fig


# ---------------- Sidebar ----------------
metrics = load_metrics()
with st.sidebar:
    model_name = st.selectbox("Active classifier", list(MODELS))
    cfg = MODELS[model_name]
    st.caption(cfg["note"])
    st.markdown("**Detection capabilities**")
    st.write("📱 SMS: smishing, lottery lures, short links")
    st.write("✉️ Email: phishing wording, look a like senders (email accuracy untested)")

model = load_model(cfg["path"])
if model is None:
    st.error("Model files not found. Run `python -m scripts.train` first.")
    st.stop()

# ---------------- Header ----------------
st.title("🛡️ ScamShield")
st.caption("Check messages and emails for spam: see why they were flagged, which links are risky and what to do next.")

tab_detect, tab_perf= st.tabs(["Message & Email Detector", "Model Performance"])

# ---------------- Detector ----------------
with tab_detect:
    left, right = st.columns(2)
    channel = left.radio("Message channel", ["SMS text message", "Email"], horizontal=True)
    threshold = right.slider("Cutoff: flag as spam at or above this score", 0.20, 0.80, 0.50, 0.05)
    right.caption(f"{cutoff_label(threshold)}: lower cutoff flags more messages, higher flags fewer.")

    main, side = st.columns([2, 1])
    with side, st.container(border=True):
        st.markdown("**Active configuration**")
        st.write(f"**Engine:** {model_name}")
        st.write(f"**Channel:** {'SMS' if channel.startswith('SMS') else 'Email'}")
        st.write(f"**Algorithm:** {cfg['algo']}")
        st.write("**Word window:** single words and pairs")
        st.write(f"**Calibration:** {cfg['calibration']}")

    with main:
        if channel.startswith("SMS"):
            st.subheader("SMS inspector")
            st.caption("Try an example:")
            sms_items = list(SMS_EXAMPLES.items())
            for i in range(0, len(sms_items), 4):
                for col, (label, text) in zip(st.columns(4), sms_items[i:i + 4]):
                    col.button(label, key=f"ex_{label}", on_click=set_fields,
                               args=({"sms_text": text, "result": None},))
            st.text_area("Message text", key="sms_text", height=150,
                         placeholder="Paste or type a message to check…")
            text = st.session_state["sms_text"]
            st.caption(f"Length: {len(text)}/160 characters · {len(text.split())} words")
            go_btn, clear = st.columns([3, 1])
            if go_btn.button("Analyze SMS", type="primary"):
                st.session_state["result"] = ("sms", scan_message(model, text, threshold))
            clear.button("Clear", key="clear_sms", on_click=set_fields, args=({"sms_text": "", "result": None},))
        else:
            st.subheader("Email inspector")
            st.caption("Try an example:")
            email_items = list(EMAIL_EXAMPLES.items())
            for i in range(0, len(email_items), 4):
                for col, (label, fields) in zip(st.columns(4), email_items[i:i + 4]):
                    col.button(label, key=f"ex_{label}", on_click=set_fields,
                               args=({**fields, "result": None},))
            st.text_input("Subject", key="email_subject")
            st.text_input("Sender address", key="email_sender")
            st.text_area("Email text", key="email_body", height=150)
            go_btn, clear = st.columns([3, 1])
            if go_btn.button("Analyze email", type="primary"):
                st.session_state["result"] = ("email", scan_email(
                    model, st.session_state["email_subject"], st.session_state["email_body"],
                    st.session_state["email_sender"] or None, threshold))
            clear.button("Clear", key="clear_email", on_click=set_fields,
                         args=({"email_subject": "", "email_sender": "", "email_body": "", "result": None},))
            st.caption("The models were trained on SMS only, so email results are untested.")

    saved = st.session_state.get("result")
    if saved and saved[0] == ("sms" if channel.startswith("SMS") else "email"):
        show_result(saved[1])

# ---------------- Performance ----------------
with tab_perf:
    if not metrics:
        st.info("No metrics file found. Run `python -m scripts.train`.")
    else:
        n = metrics["dataset_summary"]["test_samples"]
        st.subheader("Model evaluation")
        st.caption(f"Scores on {n:,} test messages the models never saw during training "
                   "(UCI SMS Spam Collection).")
        m = metrics[cfg["key"]]
        st.markdown(f"**{model_name}**")
        (tn, fp), (fn, tp) = m["confusion_matrix"]
        cards = [
            ("Accuracy", f"{m['accuracy']:.2%}", f"{tn + tp:,} of {tn + fp + fn + tp:,} messages were classified correctly."),
            ("Spam precision", f"{m['precision']:.2%}", f"Of {tp + fp} messages flagged as spam, {tp} really were spam."),
            ("Spam recall", f"{m['recall']:.2%}", f"Of {tp + fn} real spam messages, {tp} were caught."),
            ("F1 score", f"{m['f1']:.2%}", "One score that balances precision and recall."),
            ("ROC-AUC", f"{m['roc_auc']:.4f}", "How well spam is ranked above normal messages. 1.0 is perfect."),
        ]
        for col, (label, value, meaning) in zip(st.columns(5), cards):
            with col, st.container(border=True):
                st.metric(label, value)
                st.caption(meaning)

        rows = [{"Model": name, "Accuracy": metrics[info["key"]]["accuracy"],
                 "Precision": metrics[info["key"]]["precision"], "Recall": metrics[info["key"]]["recall"],
                 "F1": metrics[info["key"]]["f1"]} for name, info in MODELS.items()]
        st.markdown("**Side by side**")
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.caption("Naive Bayes flags only when very sure (high precision, lower recall). "
                   "The SVM catches more spam but raises a few more false alarms.")

        st.subheader("Confusion matrices (cutoff 0.50)")
        for col, (name, info) in zip(st.columns(2), MODELS.items()):
            cm = metrics[info["key"]]["confusion_matrix"]
            (tn, fp), (fn, tp) = cm
            col.plotly_chart(confusion_figure(cm, name), key=f"cm_{info['key']}")
            col.write(f"Caught **{tp}** of {tp + fn} spam messages. Wrongly flagged **{fp}** of {tn + fp} normal ones.")
            col.caption(f"How to read it: top-left ({tn}) normal messages correctly left alone; "
                        f"top-right ({fp}) false alarms; bottom-left ({fn}) spam that was missed; "
                        f"bottom-right ({tp}) spam that was caught. More in the diagonal (top-left and "
                        f"bottom-right) means a better model.") 