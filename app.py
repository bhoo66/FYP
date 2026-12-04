import streamlit as st

st.set_page_config(layout="wide",page_icon=":material/hub:")
pages=[st.Page("app_pages/"+path,title=title,icon=f":material/{icon}:") for path,title,icon in [
    ("home.py","Home","home"),("prediction.py","Drug interaction prediction","biotech"),
    ("explanations.py","Explainable AI","account_tree"),("dataset.py","Dataset analysis","dataset"),
    ("performance.py","Model performance","monitoring"),("research.py","About the research","article")]]
nav=st.navigation(pages)
st.sidebar.caption("Research prototype. Never use these scores to decide whether medications are safe to combine.")
nav.run()
