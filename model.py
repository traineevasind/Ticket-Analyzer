import streamlit as st 
import pandas as pd 
import numpy as np
import re
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity




st.set_page_config(
    page_title="Ticket Analyzer",
    layout="wide"
)

st.title("Jira AI Ticket Analysis System")
st.markdown("Semantic analysis, clustering & relationship detection")


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9 ]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

model = load_model()

uploaded_file = st.file_uploader(
    "📤 Upload Jira Excel File",
    type=["xlsx"]
)



if uploaded_file:

    # -------------------------------------------------
    # LOAD DATA
    # -------------------------------------------------
    df = pd.read_excel(uploaded_file)
    

    if "Issue_Header" not in df.columns:
        st.error("❌ Excel file must contain 'Issue_Header' column")
        st.stop()

    st.success("✅ File loaded successfully")


    df["clean_issue"] = df["Issue_Header"].apply(clean_text)

    

    with st.spinner("🔄 Understanding issue meanings..."):
        embeddings = model.encode(
            df["clean_issue"].tolist(),
            show_progress_bar=False
        )

    N_CLUSTERS = st.number_input("Enter required cluster",min_value=5,max_value=10,step=1)
    st.write("Cluster:",N_CLUSTERS)
    kmeans = KMeans(
        n_clusters=N_CLUSTERS,
        random_state=42,
        n_init=10
    )
    df["cluster"] = kmeans.fit_predict(embeddings)

    similarity_matrix = cosine_similarity(embeddings)
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("📊 Cluster Distribution")
        st.bar_chart(df["cluster"].value_counts().sort_index())

    with col2:
        st.subheader("📄 Sample Tickets")
        st.dataframe(df[["Issue_Type","clean_issue", "cluster"]])
    
    st.subheader("🗂️ Explore Issues by Cluster")

    selected_cluster = st.selectbox(
        "Select Cluster",
        sorted(df["cluster"].unique())
    )
    
    df["Created_Date"] = pd.to_datetime(df["1st_Update_DateTime"])
    df["Resolved_Date"] = pd.to_datetime(df["Last_Update_DateTime"])
    df["Resolution_Time_Hours"] = ((
    df["Resolved_Date"] - df["Created_Date"]
    ).dt.total_seconds() / 3600).round(1)


    cluster_df = df[df["cluster"] == selected_cluster]
    st.write(f"Total issues in cluster {selected_cluster}: {len(cluster_df)}")
    st.dataframe(cluster_df[["Issue_Header","Issue_Type",'Created_Date','Resolved_Date',"Resolution_Time_Hours"]], use_container_width=True)


    st.subheader("🔍 Find Similar Issues")

    issue_index = st.number_input(
        "Enter ticket index",
        min_value=0,
        max_value=len(df) - 1,
        step=1
    )

    st.markdown("**Selected Issue:**")
    st.info(df.loc[issue_index, "Issue_Header"])

    top_similar = similarity_matrix[issue_index].argsort()[-6:-1][::-1]

    st.markdown("**Most Similar Issues:**")
    for idx in top_similar:
        st.write("•", df.loc[idx, "Issue_Header"])

    st.subheader('Over all Ticket Resolution time')
    df.reset_index(drop=True, inplace=True)
    df.index = df.index + 1
    df["Created_Date"] = pd.to_datetime(df["1st_Update_DateTime"])
    df["Resolved_Date"] = pd.to_datetime(df["Last_Update_DateTime"])
    df["Resolution_Time_Hours"] = ((
    df["Resolved_Date"] - df["Created_Date"]
    ).dt.total_seconds() / 3600).round(1)
    st.dataframe(df[["Issue_Header","Issue_Type",'Created_Date','Resolved_Date',"Resolution_Time_Hours"]])





    # from sklearn.metrics import silhouette_score
    # df["cluster"] = kmeans.fit_predict(embeddings)
    # sil_score = silhouette_score(embeddings, df["cluster"])
    

    # st.subheader("📐 Model Evaluation")

    # st.metric(
    # label="Silhouette Score",
    # value=round(sil_score, 3)
    # )

    # if sil_score >= 0.5:
    #     st.success("✅ Strong cluster separation")
    # elif sil_score >= 0.3:
    #     st.info("ℹ️ Acceptable clustering for text data")
    # else:
    #     st.warning("⚠️ Weak clustering – consider tuning clusters")


else:
    st.info("👆 Upload a Jira Excel file to start analysis")







    # st.subheader("⬇️ Download AI Results")

    # st.download_button(
    #     label="Download Clustered Data (CSV)",
    #     data=df.to_csv(index=False),
    #     file_name="jira_ai_analysis_results.csv",
    #     mime="text/csv"
    # )
    