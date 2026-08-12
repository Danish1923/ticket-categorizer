# Auto Email/Ticket Categorizer
'''Note: Install the pandas and Scikit-learn package before run the program
->Installation Guide (pip install pandas scikit-learn)'''
import re
import sys
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

RANDOM_STATE = 42
CONFIDENCE_THRESHOLD = 0.60  # below this -> route to manual review

# Keyword rules for the bonus "priority" tag (simple, explainable, no ML needed)
URGENT_KEYWORDS = [
    "down", "urgent", "not working", "asap", "immediately", "broken",
    "crash", "crashed", "outage", "failed", "cannot access", "can't access",
    "emergency", "critical", "blocked", "lost access"
]

# Data
def build_dataset() -> pd.DataFrame:
    """
    Small labeled dataset of support tickets: (text, category).
    Replace this with pd.read_csv(...) if a real dataset file is provided.
    """
    data = [
        # Billing
        ("Invoice not received for last month's subscription", "Billing"),
        ("I was charged twice for the same order, please refund", "Billing"),
        ("My payment failed but the amount was still deducted", "Billing"),
        ("Requesting a copy of my billing statement for March", "Billing"),
        ("Refund delayed for the cancelled plan, it's been 10 days", "Billing"),
        ("Can you explain the extra charge on my credit card statement", "Billing"),
        ("How do I update my payment method on file", "Billing"),
        ("The discount coupon was not applied to my invoice", "Billing"),
        ("I need to downgrade my plan and get a prorated refund", "Billing"),
        ("Billing cycle date is wrong on my account", "Billing"),
        ("Why was I charged an annual fee instead of monthly", "Billing"),
        ("Please cancel my subscription and confirm the final invoice", "Billing"),
        ("Credit card on file expired, payment did not go through", "Billing"),
        ("I want a detailed breakdown of charges for this quarter", "Billing"),
        ("Duplicate transaction appeared on my bank statement", "Billing"),
        ("Upgrade cost was not reflected correctly in the invoice", "Billing"),
        ("Tax amount seems incorrect on the latest receipt", "Billing"),
        ("Auto-renewal charged me after I had already cancelled", "Billing"),
        ("Need an invoice with our company GST number included", "Billing"),
        ("The promo code gave the wrong discount amount", "Billing"),

        # Technical
        ("App crashes every time I try to log in", "Technical"),
        ("API returns a 500 error when I call the /users endpoint", "Technical"),
        ("Website is down, getting a connection timeout error", "Technical"),
        ("Unable to upload files, the upload button does nothing", "Technical"),
        ("Getting a blank white screen after the latest update", "Technical"),
        ("Login page keeps redirecting in a loop", "Technical"),
        ("Mobile app freezes on the dashboard screen", "Technical"),
        ("Data is not syncing between desktop and mobile app", "Technical"),
        ("Error 403 forbidden when accessing my saved reports", "Technical"),
        ("The search feature returns no results even for valid queries", "Technical"),
        ("Password reset email never arrives in my inbox", "Technical"),
        ("Integration with our CRM stopped working after the update", "Technical"),
        ("The export to PDF button throws a server error", "Technical"),
        ("Two factor authentication code is not being sent", "Technical"),
        ("Dashboard charts are not loading, spinner runs forever", "Technical"),
        ("Getting SSL certificate errors when accessing the portal", "Technical"),
        ("The app crashed and I lost all unsaved changes", "Technical"),
        ("Notifications are not being delivered to my device", "Technical"),
        ("Cannot access my account, it keeps saying invalid session", "Technical"),
        ("Bulk import feature fails halfway through large files", "Technical"),

        # HR
        ("What is my current leave balance for this year", "HR"),
        ("How do I apply for maternity leave", "HR"),
        ("Requesting a copy of my employment verification letter", "HR"),
        ("When will this month's salary be credited", "HR"),
        ("I need to update my bank account details for payroll", "HR"),
        ("What is the process for submitting a reimbursement claim", "HR"),
        ("Requesting approval for work from home next week", "HR"),
        ("How many casual leaves am I entitled to this quarter", "HR"),
        ("I want to know the notice period for resignation", "HR"),
        ("Please share the holiday calendar for this year", "HR"),
        ("My provident fund contribution seems incorrect this month", "HR"),
        ("How do I enroll in the health insurance plan", "HR"),
        ("Requesting my appraisal and performance review documents", "HR"),
        ("I need details about the referral bonus policy", "HR"),
        ("Can you extend my probation review meeting to next week", "HR"),
        ("What documents are required for onboarding a new employee", "HR"),
        ("I would like to raise a complaint about a coworker", "HR"),
        ("How do I apply for an internal job transfer", "HR"),
        ("Please update my address in the HR records", "HR"),
        ("What is the company's policy on sick leave carryover", "HR"),

        # General
        ("What are your business hours on weekends", "General"),
        ("Just wanted to say thanks, great product overall", "General"),
        ("Can you send me your company brochure", "General"),
        ("Do you have an office in Bangalore", "General"),
        ("What integrations does your platform support", "General"),
        ("I'd like to schedule a demo of your product", "General"),
        ("General question about your pricing tiers", "General"),
        ("Is there a mobile app available for this service", "General"),
        ("How do I contact your sales team", "General"),
        ("Just checking if you support multiple languages", "General"),
        ("Where can I find your privacy policy", "General"),
        ("Do you offer discounts for students or nonprofits", "General"),
        ("What's the difference between the free and pro plan", "General"),
        ("I'm curious about your data retention policy", "General"),
        ("Can I get a walkthrough of the platform features", "General"),
        ("How long have you been in business", "General"),
        ("Do you have a referral program for customers", "General"),
        ("What's the best way to reach customer support", "General"),
        ("Just providing some general feedback about the UI", "General"),
        ("Are there any upcoming webinars or product updates", "General"),
    ]
    return pd.DataFrame(data, columns=["text", "category"])

# Preprocessing
def clean_text(text: str) -> str:
    """Lowercase + strip punctuation/extra whitespace/noise.
    Stopword removal itself is handled by TfidfVectorizer(stop_words='english')."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)   # strip punctuation
    text = re.sub(r"\s+", " ", text).strip()   # collapse whitespace
    return text

# 3. Priority Tagging (bonus, rule-based, layered on top of the ML prediction)
def get_priority(raw_text: str) -> str:
    lowered = raw_text.lower()
    for kw in URGENT_KEYWORDS:
        if kw in lowered:
            return "URGENT"
    return "normal"

# Train + Evaluate
def train_and_evaluate(df: pd.DataFrame):
    df["clean_text"] = df["text"].apply(clean_text)

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"], df["category"],
        test_size=0.25, random_state=RANDOM_STATE, stratify=df["category"]
    )

    # ngram_range=(1,2) lets the model catch short phrases like "not working"
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=1)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    # lower alpha lets the model be more decisive on a small vocabulary like this one.
    model = MultinomialNB(alpha=0.3)
    model.fit(X_train_vec, y_train)

    y_pred = model.predict(X_test_vec)

    print("=" * 60)
    print("MODEL EVALUATION")
    print("=" * 60)
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.2%}\n")
    print("Classification report:")
    print(classification_report(y_test, y_pred))

    labels = sorted(df["category"].unique())
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    print("Confusion matrix (rows=actual, cols=predicted):")
    cm_df = pd.DataFrame(cm, index=labels, columns=labels)
    print(cm_df)
    print()

    return model, vectorizer



# Prediction(with confidence score + review threshold + priority tag)
def classify_ticket(raw_text: str, model, vectorizer):
    cleaned = clean_text(raw_text)
    vec = vectorizer.transform([cleaned])

    probs = model.predict_proba(vec)[0]
    classes = model.classes_
    best_idx = probs.argmax()
    predicted_label = classes[best_idx]
    confidence = probs[best_idx]

    needs_review = confidence < CONFIDENCE_THRESHOLD
    priority = get_priority(raw_text)

    return {
        "text": raw_text,
        "predicted_category": predicted_label,
        "confidence": confidence,
        "needs_human_review": needs_review,
        "priority": priority,
    }


def print_result(result: dict):
    flag = "  [NEEDS HUMAN REVIEW]" if result["needs_human_review"] else ""
    print(f"Ticket: \"{result['text']}\"")
    print(f"  -> Category: {result['predicted_category']} "
          f"(confidence: {result['confidence']:.1%}){flag}")
    print(f"  -> Priority: {result['priority']}")
    print()



# 5+ new sample tickets written for this assessment
SAMPLE_NEW_TICKETS = [
    "My credit card was billed twice this month, please fix it urgently",
    "The mobile app keeps crashing whenever I open the reports tab",
    "Can I get information on the maternity leave policy",
    "Do you offer a free trial before purchasing the pro plan",
    "Website is down and none of our team can log in, this is urgent",
    "I think there's an error on my invoice from last week",
    "Just wondering what your customer support hours are",
]


def run_demo(model, vectorizer):
    print("=" * 60)
    print("PREDICTIONS ON NEW UNSEEN TICKETS")
    print("=" * 60)
    for ticket in SAMPLE_NEW_TICKETS:
        result = classify_ticket(ticket, model, vectorizer)
        print_result(result)


# interactive CLI live demo
def interactive_cli(model, vectorizer):
    print("=" * 60)
    print("LIVE TICKET CLASSIFIER (type a ticket, or 'quit' to exit)")
    print("=" * 60)
    while True:
        try:
            user_input = input("\nEnter a ticket: ").strip()
        except EOFError:
            break
        if not user_input or user_input.lower() in ("quit", "exit"):
            print("Exiting live demo.")
            break
        result = classify_ticket(user_input, model, vectorizer)
        print_result(result)

# main
if __name__ == "__main__":
    dataset = build_dataset()
    trained_model, tfidf_vectorizer = train_and_evaluate(dataset)
    run_demo(trained_model, tfidf_vectorizer)

    if "--live" in sys.argv:
        interactive_cli(trained_model, tfidf_vectorizer)


