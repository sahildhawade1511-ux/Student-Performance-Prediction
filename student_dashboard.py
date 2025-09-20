import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Set page config FIRST
st.set_page_config(layout="wide", page_title="Student Performance Dashboard", page_icon="🎓")

# Custom CSS
st.markdown("""
<style>
    .main {
        background-color: #f8f9fa;
    }
    .css-18e3th9 {
        padding: 2rem 1rem;
    }
    .css-1d391kg {
        padding: 2rem 1rem;
    }
    .metric-label, .metric-value {
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# Load Data
def load_data():
    df = pd.read_csv("student-mat.csv", sep=";")
    df["StudentID"] = [f"S{i}" for i in range(len(df))]
    df["avg_grade"] = (df["G1"] + df["G2"] + df["G3"]) / 3
    df["performance"] = df["avg_grade"].apply(lambda x: "Pass" if x >= 10 else "Fail")
    df["improvement"] = df["G3"] - df["G1"]
    return df

# Train model
def train_model(df):
    df_encoded = pd.get_dummies(df.drop(columns=["G1", "G2", "G3", "avg_grade", "StudentID", "improvement"]), drop_first=True)
    df_encoded["performance"] = df["performance"].map({"Pass": 1, "Fail": 0})
    X = df_encoded.drop(columns=["performance"])
    y = df_encoded["performance"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestClassifier()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    metrics = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1 Score": f1_score(y_test, y_pred)
    }
    return model, X, y, metrics

# Load Data and Train Model
df = load_data()
model, X, y, metrics = train_model(df)
df["risk_score"] = model.predict_proba(X)[:, 0]
at_risk = df[df["risk_score"] > 0.6]

# Sidebar Navigation
st.sidebar.title("📚 Navigation")
page = st.sidebar.radio("Go to", ["🏠 Home", "📊 Visualizations", "📈 Model Performance", "👨‍🎓 Individual Student Dashboard"])

if page == "🏠 Home":
    st.title("🎓 Student Performance Analytics")
    st.subheader("Welcome to the Student Dashboard")
    st.markdown("Use the sidebar to explore visualizations, model results, and detailed student analytics.")

    st.markdown("---")
    st.markdown("### 🔍 Search Student")
    search_id = st.selectbox("Select Student ID", df["StudentID"])
    if search_id:
        student_row = df[df["StudentID"] == search_id]
        student_index = student_row.index[0]
        student_features = X.loc[student_index].values.reshape(1, -1)
        student_prediction = model.predict(student_features)[0]
        student_proba = model.predict_proba(student_features)[0][1]

        col1, col2 = st.columns(2)
        with col1:
            st.metric("Prediction", "✅ Pass" if student_prediction == 1 else "❌ Fail")
        with col2:
            st.metric("Confidence", f"{student_proba * 100:.2f}%")

        st.markdown("### 📋 Student Details")
        st.dataframe(student_row)

    st.markdown("---")
    st.markdown("### 📊 Summary")
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Students", len(df))
    col2.metric("Passing Students", len(df[df["performance"] == "Pass"]))
    col3.metric("Failing Students", len(df[df["performance"] == "Fail"]))

    st.markdown("### 🏅 Highlights")
    top_performer = df.sort_values(by="avg_grade", ascending=False).iloc[0]
    lowest_performer = df.sort_values(by="avg_grade", ascending=True).iloc[0]
    most_improved = df.sort_values(by="improvement", ascending=False).iloc[0]

    st.markdown(f"**Top Performer:** {top_performer['StudentID']} | Avg Grade: {top_performer['avg_grade']:.2f}")
    st.markdown(f"**Lowest Performer:** {lowest_performer['StudentID']} | Avg Grade: {lowest_performer['avg_grade']:.2f}")
    st.markdown(f"**Most Improved:** {most_improved['StudentID']} | Improvement: {most_improved['improvement']}")

    st.markdown("### ⚠️ Students at Risk")
    st.dataframe(at_risk[["StudentID", "school", "sex", "age", "absences", "avg_grade", "risk_score"]].sort_values(by="risk_score", ascending=False))

elif page == "📊 Visualizations":
    st.title("📊 Visual Analysis")
    with st.expander("📈 Grade Distribution"):
        fig, ax = plt.subplots()
        sns.histplot(df["avg_grade"], bins=10, kde=True, ax=ax, color="#6c5ce7")
        ax.set_xlabel("Average Grade")
        ax.set_ylabel("Number of Students")
        ax.set_title("Distribution of Average Grades")
        st.pyplot(fig)

    with st.expander("📉 Absences vs Grades"):
        fig2, ax2 = plt.subplots()
        sns.scatterplot(x=df["absences"], y=df["avg_grade"], hue=df["performance"], ax=ax2, palette="coolwarm")
        ax2.set_xlabel("Absences")
        ax2.set_ylabel("Average Grade")
        ax2.set_title("Absences vs Grade")
        st.pyplot(fig2)

    with st.expander("📚 Study Time vs Performance"):
        fig3, ax3 = plt.subplots()
        sns.boxplot(x=df["studytime"], y=df["avg_grade"], hue=df["performance"], ax=ax3, palette="Set2")
        ax3.set_xlabel("Study Time (Level)")
        ax3.set_ylabel("Average Grade")
        ax3.set_title("Study Time vs Performance")
        st.pyplot(fig3)

elif page == "📈 Model Performance":
    st.title("📈 Model Performance Scorecard")
    st.markdown("### 📋 Evaluation Metrics")
    col4, col5, col6, col7 = st.columns(4)
    col4.metric("Accuracy", f"{metrics['Accuracy']:.2f}")
    col5.metric("Precision", f"{metrics['Precision']:.2f}")
    col6.metric("Recall", f"{metrics['Recall']:.2f}")
    col7.metric("F1 Score", f"{metrics['F1 Score']:.2f}")

elif page == "👨‍🎓 Individual Student Dashboard":
    st.title("👨‍🎓 Student Dashboard")
    selected_id = st.selectbox("Select Student ID", df["StudentID"])
    student_data = df[df["StudentID"] == selected_id]
    student_index = student_data.index[0]
    student_features = X.loc[student_index].values.reshape(1, -1)
    prediction = model.predict(student_features)[0]
    confidence = model.predict_proba(student_features)[0][1]

    col1, col2 = st.columns(2)
    col1.metric("Prediction", "✅ Pass" if prediction == 1 else "❌ Fail")
    col2.metric("Confidence", f"{confidence * 100:.2f}%")

    st.markdown("### 📋 Student Information")
    st.dataframe(student_data)

    st.markdown("### 📈 Grade Progression")
    fig3, ax3 = plt.subplots()
    ax3.plot([1, 2, 3], student_data[["G1", "G2", "G3"]].values[0], marker="o", color="#00cec9")
    ax3.set_xticks([1, 2, 3])
    ax3.set_xticklabels(["G1", "G2", "G3"])
    ax3.set_title("Performance Over Terms")
    ax3.set_ylabel("Grade")
    st.pyplot(fig3)

st.success("✅ Dashboard loaded successfully.")
