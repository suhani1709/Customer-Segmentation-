import streamlit as st
import pandas as pd
import joblib

# -----------------------------------
# PAGE CONFIG
# -----------------------------------

st.set_page_config(
    page_title="Customer Analytics Dashboard",
    page_icon="📊",
    layout="wide"
)

# -----------------------------------
# LOAD MODEL
# -----------------------------------

kmean = joblib.load("kmeans_model.pkl")
scaler = joblib.load("scaler.pkl")

# -----------------------------------
# CUSTOM CSS
# -----------------------------------

st.markdown("""
<style>

.stApp{
background:
linear-gradient(
135deg,
#071426,
#0D274D,
#1E4D8F
);
color:white;
}

.main-title{
text-align:center;
font-size:55px;
font-weight:800;

background:
linear-gradient(
90deg,
#4FACFE,
#00F2FE
);

-webkit-background-clip:text;
-webkit-text-fill-color:transparent;

margin-bottom:10px;
}

.sub-title{
text-align:center;
color:#CBD5E1;
font-size:18px;
margin-bottom:35px;
}

.card{
background:
rgba(255,255,255,.08);

backdrop-filter:
blur(15px);

padding:25px;

border-radius:22px;

margin-bottom:20px;

box-shadow:
0 10px 35px
rgba(0,0,0,.25);
}

[data-testid="stMetric"]{

background:
rgba(255,255,255,.08);

padding:18px;

border-radius:15px;

}

.stButton>button{

width:100%;

height:60px;

font-size:22px;

font-weight:bold;

border:none;

border-radius:15px;

background:
linear-gradient(
90deg,
#00C6FF,
#0072FF
);

color:white;

}

.stButton>button:hover{

transform:scale(1.02);

}

.result{

background:
linear-gradient(
135deg,
#00B09B,
#96C93D
);

padding:35px;

border-radius:25px;

text-align:center;

font-size:30px;

font-weight:700;

color:white;

margin-top:20px;

}

.footer{

text-align:center;

padding:20px;

color:#AAB7C7;

}

</style>
""", unsafe_allow_html=True)

# -----------------------------------
# HEADER
# -----------------------------------

st.markdown(
"""
<div class='main-title'>
📊 Customer Analytics Dashboard
</div>
""",
unsafe_allow_html=True
)

st.markdown(
"""
<div class='sub-title'>
Predict customer behavior using Machine Learning
</div>
""",
unsafe_allow_html=True
)

# -----------------------------------
# LAYOUT
# -----------------------------------

left, right = st.columns([2,1])

# -----------------------------------
# INPUT SECTION
# -----------------------------------

with left:

    st.markdown("<div class='card'>",
                unsafe_allow_html=True)

    st.subheader("🧾 Customer Details")

    age = st.slider(
        "Age",
        18,
        100,
        35
    )

    income = st.slider(
        "Income (₹)",
        0,
        200000,
        50000
    )

    spending = st.slider(
        "Total Spending",
        0,
        5000,
        1000
    )

    web_purchase = st.slider(
        "Web Purchases",
        0,
        100,
        10
    )

    store_purchase = st.slider(
        "Store Purchases",
        0,
        100,
        10
    )

    visits = st.slider(
        "Website Visits",
        0,
        50,
        5
    )

    recency = st.slider(
        "Recency",
        0,
        365,
        30
    )

    predict = st.button(
        "✨ Predict Customer"
    )

    st.markdown(
        "</div>",
        unsafe_allow_html=True
    )

# -----------------------------------
# SUMMARY
# -----------------------------------

with right:

    st.markdown(
        "<div class='card'>",
        unsafe_allow_html=True
    )

    st.subheader("📈 Customer Summary")

    st.metric(
        "💵 Income",
        f"₹{income:,}"
    )

    st.metric(
        "🛍 Spending",
        spending
    )

    st.metric(
        "🌐 Visits",
        visits
    )

    st.metric(
        "📅 Recency",
        recency
    )

    st.markdown(
        "</div>",
        unsafe_allow_html=True
    )

# -----------------------------------
# CREATE INPUT DATA
# -----------------------------------

input_df = pd.DataFrame({

"Age":[age],

"Income":[income],

"Total_Spending":[spending],

"NumWebPurchases":[web_purchase],

"NumStorePurchases":[store_purchase],

"NumWebVisitsMonth":[visits],

"Recency":[recency]

})

# -----------------------------------
# PREDICTION
# -----------------------------------

if predict:

    scaled = scaler.transform(
        input_df
    )

    cluster = kmean.predict(
        scaled
    )[0]

    segments = {

        0:"🌟 Premium Customer",

        1:"🛍 Regular Customer",

        2:"💰 Budget Customer",

        3:"🔥 Active Customer"

    }

    st.markdown(
f"""
<div class='result'>

Predicted Customer Segment

<br><br>

Cluster Number: <b>{cluster}</b>

<br><br>

{segments.get(cluster)}

</div>
""",
unsafe_allow_html=True
)

# -----------------------------------
# DATA TABLE
# -----------------------------------

st.markdown("---")

st.subheader(
"📋 Entered Customer Data"
)

st.dataframe(
input_df,
use_container_width=True
)

# -----------------------------------
# FOOTER
# -----------------------------------

st.markdown(
"""
<div class='footer'>
Customer Analytics Dashboard © 2026
</div>
""",
unsafe_allow_html=True
)