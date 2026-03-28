import sys
import subprocess
import os

# Intercept native execution and auto-launch Streamlit BEFORE loading elements
if "streamlit" not in sys.modules and "streamlit" not in sys.argv[0]:
    subprocess.run([sys.executable, "-m", "streamlit", "run", __file__] + sys.argv[1:])
    sys.exit(0)

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from evaluator import generate_text, evaluate_text, EvaluationMetrics
from db_utils import init_db, save_evaluation, get_all_evaluations

init_db()

# Configure page settings
st.set_page_config(
    page_title="Adaptive & Explainable LLM Eval",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better aesthetics
st.markdown("""
<style>
.main .block-container {
    padding-top: 2rem;
}
.metric-box {
    background-color: #f0f2f6;
    border-radius: 10px;
    padding: 15px;
    margin-bottom: 10px;
    border-left: 5px solid #4CAF50;
}
.metric-title {
    font-weight: bold;
    color: #1f2937;
    margin-bottom: 5px;
}
.suspicious-text {
    background-color: #ffebee;
    border-left: 4px solid #f44336;
    padding: 10px;
    margin: 5px 0;
    border-radius: 4px;
}
</style>
""", unsafe_allow_html=True)

# Helper function to plot radar chart
def plot_radar_chart(metrics: EvaluationMetrics, title="Evaluation Radar"):
    categories = ['Accuracy', 'Clarity', 'Completeness', 'Reasoning', 'Hallucination Risk', 'Instruction Following']
    values = [
        metrics.accuracy,
        metrics.clarity,
        metrics.completeness,
        metrics.reasoning,
        metrics.hallucination_risk,
        metrics.instruction_following
    ]
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatterpolar(
        r=values + [values[0]],
        theta=categories + [categories[0]],
        fill='toself',
        name='Scores',
        line_color='#4CAF50'
    ))
    
    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 100]
            )),
        showlegend=False,
        title=title
    )
    
    return fig

# Helper to plot comparison radar
def plot_comparison_radar(m1: EvaluationMetrics, name1: str, m2: EvaluationMetrics, name2: str):
    categories = ['Accuracy', 'Clarity', 'Completeness', 'Reasoning', 'Hallucination Risk', 'Instruction Following']
    
    v1 = [m1.accuracy, m1.clarity, m1.completeness, m1.reasoning, m1.hallucination_risk, m1.instruction_following]
    v2 = [m2.accuracy, m2.clarity, m2.completeness, m2.reasoning, m2.hallucination_risk, m2.instruction_following]
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatterpolar(
        r=v1 + [v1[0]],
        theta=categories + [categories[0]],
        fill='toself',
        name=name1,
        line_color='#2196F3'
    ))
    
    fig.add_trace(go.Scatterpolar(
        r=v2 + [v2[0]],
        theta=categories + [categories[0]],
        fill='toself',
        name=name2,
        line_color='#FF9800'
    ))
    
    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 100])
        ),
        showlegend=True,
        title="Model Comparison"
    )
    
    return fig

# Render evaluation results UI
def render_evaluation(metrics: EvaluationMetrics, model_name: str):
    # Overall Score & Classification
    col1, col2, col3 = st.columns([1, 1, 2])
    with col1:
        st.metric(label="Overall Score", value=f"{metrics.overall_score}/100")
    with col2:
        st.metric(label="Classification", value=f"{metrics.classification}")
    with col3:
        st.metric(label="Inferred Question Type", value=metrics.question_type.title())
    
    st.divider()
    
    c1, c2 = st.columns([1, 1])
    
    with c1:
        st.subheader("Metric breakdown")
        st.plotly_chart(plot_radar_chart(metrics, f"{model_name} Scores"), use_container_width=True)
        
    with c2:
        st.subheader("Explainability")
        
        with st.expander("Accuracy", expanded=True):
            st.write(f"**Score:** {metrics.accuracy}")
            st.write(metrics.accuracy_rationale)
            
        with st.expander("Clarity"):
            st.write(f"**Score:** {metrics.clarity}")
            st.write(metrics.clarity_rationale)

        with st.expander("Completeness"):
            st.write(f"**Score:** {metrics.completeness}")
            st.write(metrics.completeness_rationale)
            
        with st.expander("Reasoning"):
            st.write(f"**Score:** {metrics.reasoning}")
            st.write(metrics.reasoning_rationale)
            
        with st.expander("Hallucination Risk"):
            st.write(f"**Score:** {metrics.hallucination_risk}")
            st.write(metrics.hallucination_rationale)

        with st.expander("Instruction Following"):
            st.write(f"**Score:** {metrics.instruction_following}")
            st.write(metrics.instruction_rationale)
            
    if metrics.suspicious_parts:
        st.subheader("Suspicious or Incorrect Content Found")
        for text in metrics.suspicious_parts:
            st.markdown(f'<div class="suspicious-text">{text}</div>', unsafe_allow_html=True)
            
# Sidebar
with st.sidebar:
    st.title("Configuration")
    api_key = st.text_input("OpenAI API Key (Optional for Demo)", type="password")
    
    if not api_key:
        st.info("Running in Demo Mode. Try asking about 'quantum computing' or 'AI ethics'.")
        
    eval_model = st.selectbox("Evaluator Model", ["gpt-4o", "gpt-4-turbo", "gpt-3.5-turbo"], index=0)
    
    st.markdown("---")
    st.markdown("### Framework Dimensions")
    st.markdown("- **Accuracy**: Correctness")
    st.markdown("- **Clarity**: Readability")
    st.markdown("- **Completeness**: Exhaustiveness")
    st.markdown("- **Reasoning**: Logic validity")
    st.markdown("- **Hallucination Risk**: Detection of fabrications")
    st.markdown("- **Instruction Following**: Constraint adherence")

st.title("Adaptive & Explainable LLM Evaluation Framework")
st.markdown("Our system not only evaluates LLM outputs but also explains why they succeed or fail, making AI more transparent and trustworthy.")

tab1, tab2, tab3, tab4, tab5 = st.tabs(["Single Evaluation", "Model Comparison", "Batch Dataset", "Database History", "About"])

with tab1:
    st.header("Single Model Evaluation")
    
    input_model = st.selectbox("Select Generator Model", ["gpt-3.5-turbo", "gpt-4o", "demo-model"])
    user_query = st.text_area("Enter your prompt / question:", height=100, 
                              placeholder="e.g., Explain quantum computing History.")
    
    if st.button("Generate & Evaluate", type="primary"):
        if not user_query.strip():
            st.warning("Please enter a question.")
        else:
            with st.spinner("Generating LLM Response..."):
                response_text = generate_text(user_query, input_model, api_key)
                
            st.markdown("### LLM Output")
            st.info(response_text)
            
            with st.spinner("Evaluating Response..."):
                metrics = evaluate_text(user_query, response_text, api_key, eval_model)
                save_evaluation(input_model, user_query, response_text, metrics)
            
            render_evaluation(metrics, input_model)

with tab2:
    st.header("Model Comparison Comparison")
    
    c1, c2 = st.columns(2)
    with c1:
        model1 = st.selectbox("Model 1", ["gpt-3.5-turbo", "gpt-4", "demo1"], index=0)
    with c2:
        model2 = st.selectbox("Model 2", ["gpt-4o", "gpt-4-turbo", "demo2"], index=0)
        
    compare_query = st.text_area("Question for Comparison:", height=100, 
                                 placeholder="e.g., Explain the core tenets of AI ethics.")
                                 
    if st.button("Compare Models", type="primary"):
        if not compare_query.strip():
            st.warning("Please enter a question.")
        else:
            col1, col2 = st.columns(2)
            
            # Generating...
            with col1:
                st.markdown(f"**Generating with {model1}...**")
                resp1 = generate_text(compare_query, model1, api_key)
            with col2:
                st.markdown(f"**Generating with {model2}...**")
                resp2 = generate_text(compare_query, model2, api_key)
                
            # Responses
            col1.info(f"**{model1}:**\\n\\n{resp1}")
            col2.info(f"**{model2}:**\\n\\n{resp2}")
            
            st.divider()
            
            # Evaluating...
            with st.spinner("Running dual evaluation..."):
                m1 = evaluate_text(compare_query, resp1, api_key, eval_model)
                save_evaluation(model1, compare_query, resp1, m1)
                
                m2 = evaluate_text(compare_query, resp2, api_key, eval_model)
                save_evaluation(model2, compare_query, resp2, m2)
                
            st.subheader("Performance Comparison")
            st.plotly_chart(plot_comparison_radar(m1, model1, m2, model2), use_container_width=True)
            
            # Side-by-side break down
            colA, colB = st.columns(2)
            with colA:
                st.markdown(f"### {model1} Results")
                render_evaluation(m1, model1)
                
            with colB:
                st.markdown(f"### {model2} Results")
                render_evaluation(m2, model2)

with tab3:
    st.header("Batch pre-trained Dataset Evaluation")
    st.markdown("Evaluate bulk queries using a local CSV or pull directly from the **Hugging Face Hub**.")
    
    data_source = st.radio("Dataset Source:", ["Upload local CSV", "Hugging Face Hub"])
    
    df = None
    
    if data_source == "Upload local CSV":
        uploaded_file = st.file_uploader("Upload CSV", type="csv")
        if uploaded_file is not None:
            try:
                df = pd.read_csv(uploaded_file)
                st.session_state['hf_df'] = df
            except Exception as e:
                st.error(f"Error processing CSV: {e}")
    else:
        st.info("Download a dataset seamlessly using the Hugging Face `datasets` library.")
        colA, colB = st.columns(2)
        with colA:
            hf_name = st.text_input("Dataset Name (e.g., 'squad_v2', 'truthful_qa')", value="squad_v2")
        with colB:
            hf_split = st.text_input("Split (e.g., 'validation', 'train')", value="validation")
        
        if st.button("Load HF Dataset"):
            with st.spinner(f"Downloading {hf_name}..."):
                try:
                    from datasets import load_dataset
                    dataset = load_dataset(hf_name, split=hf_split)
                    df_temp = dataset.to_pandas()
                    if len(df_temp) > 50:
                        st.warning("Dataset is very large. Cropping to the first 50 rows for this live demonstration.")
                        df_temp = df_temp.head(50)
                    st.session_state['hf_df'] = df_temp
                    st.success(f"Successfully loaded {len(df_temp)} rows from {hf_name}!")
                except Exception as e:
                    st.error(f"Failed to load dataset: {e}")
                    
    if 'hf_df' in st.session_state and st.session_state['hf_df'] is not None:
        df = st.session_state['hf_df']
        st.markdown("### Dataset Preview")
        st.dataframe(df.head(3), use_container_width=True)
        
        possible_cols = [c for c in df.columns if df[c].dtype == 'object']
        
        q_col = "Default"
        if len(possible_cols) > 0:
            q_col = st.selectbox("Select the Column containing the Prompt/Question:", possible_cols)
        else:
            q_col = st.selectbox("Select the Column:", df.columns)
            
        batch_model = st.selectbox("Generator Model for Batch", ["gpt-3.5-turbo", "gpt-4o", "demo-model"], key="batch_model")
        
        if st.button("Run Batch Evaluation", type="primary"):
            st.write(f"Processing {len(df)} rows from dataset...")
            progress_bar = st.progress(0)
            results = []
            
            for i, row in df.iterrows():
                q = str(row[q_col])
                ans = generate_text(q, batch_model, api_key)
                met = evaluate_text(q, ans, api_key, eval_model)
                save_evaluation(batch_model, q, ans, met)
                
                results.append({
                    "Question": q[:50] + "...",
                    "Score": met.overall_score,
                    "Class": met.classification,
                    "Acc": met.accuracy,
                    "Clar": met.clarity,
                    "Comp": met.completeness,
                    "Reas": met.reasoning,
                    "HallucRisk": met.hallucination_risk,
                    "Inst": met.instruction_following
                })
                progress_bar.progress((i + 1) / len(df))
                
            st.success("Batch Processing Complete!")
            st.dataframe(pd.DataFrame(results), use_container_width=True)

with tab4:
    st.header("Database History")
    st.markdown("All past queries and evaluations have been stored correctly inside your local database.")
    if st.button("Refresh Global History"):
        pass 
    
    records = get_all_evaluations()
    if records:
        df_records = pd.DataFrame(records)
        df_show = df_records[['timestamp', 'model_name', 'overall_score', 'classification', 'question_type']]
        st.dataframe(df_show, use_container_width=True)
        
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Evaluations", len(df_records))
        c2.metric("Average Score", round(df_records['overall_score'].mean(), 1))
        c3.metric("Reliable Classification %", f"{round(len(df_records[df_records['classification'] == 'Reliable']) / len(df_records) * 100, 1)}%")
        
        with st.expander("View Full Raw Database Data"):
            st.dataframe(df_records)
    else:
        st.info("No logs in database yet. Run some evaluations!")

with tab5:
    st.header("About This Framework")
    st.markdown("""
    ### What is this?
    This framework allows you to robustly evaluate Large Language Models (LLMs) dynamically based on specific metrics. 
    It acts as an **LLM-as-a-judge**, parsing answers from a generator model and using an evaluator model (like GPT-4o) to scrutinize the text.
    
    ### Core Dimensions Evaluated:
    - **Accuracy:** General correctness of the answer concerning the prompt.
    - **Clarity:** How easy the response is to understand and read.
    - **Completeness:** How thoroughly the answer addresses the prompt.
    - **Reasoning:** Analyzes whether the logic follows a sound path.
    - **Hallucination Risk:** Flags made-up information or ungrounded claims.
    - **Instruction Following:** Assesses accuracy of following structural constraints.
    
    ### Adaptive Evaluation:
    The framework dynamically adapts to the nature of the prompt, assessing whether it is `factual`, `reasoning`, or `open-ended`, providing deeper, context-aware analysis.
    
    *Built for demonstration of AI safety and reliability.*
    """)
