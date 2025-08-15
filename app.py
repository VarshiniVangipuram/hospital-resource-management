# Add these imports at the top (around line 8)
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.linear_model import LinearRegression
import calendar
from prophet import Prophet

# Hospital Resource Allocation System with Realistic Admission Times
# Streamlit Application with Modern UI

# Install required packages (uncomment if running locally)
# !pip install streamlit pandas numpy scikit-learn matplotlib seaborn

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_absolute_error, accuracy_score, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# Streamlit App Configuration
st.set_page_config(
    page_title="🏥 Hospital Resource Optimization",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Create artificial dataset with realistic admission times
def create_artificial_data():
    np.random.seed(42)
    num_patients = 1000
    genders = np.random.choice(['Male', 'Female'], size=num_patients)
    ages = np.random.randint(1, 100, size=num_patients)
    diseases = np.random.choice(['Cardiac', 'Respiratory', 'Gastro', 'Neurological', 'Orthopedic'], 
                              size=num_patients, p=[0.2, 0.3, 0.15, 0.15, 0.2])
    los = np.random.randint(1, 30, size=num_patients)  # length of stay
    severity = np.random.choice([1, 2, 3, 4], size=num_patients, p=[0.1, 0.3, 0.4, 0.2])
    # Generate realistic admission times (normal distribution peaking at 3PM)
    hours = np.clip(np.random.normal(loc=15, scale=5, size=num_patients).astype(int), 0, 23)
    minutes = np.random.randint(0, 60, size=num_patients)
    # Spread admissions across a year
    base_date = pd.to_datetime('2022-01-01')
    date_offsets = np.random.randint(0, 365, size=num_patients)
    admission_dates = [base_date + pd.Timedelta(days=offset, hours=hour, minutes=minute) 
                      for offset, hour, minute in zip(date_offsets, hours, minutes)]
    # Add resource usage data
    saline_bottles = np.random.randint(1, 10, size=num_patients)
    dialysis_machines = np.random.choice([0, 1], size=num_patients, p=[0.9, 0.1])
    oxygen_masks = np.random.choice([0, 1], size=num_patients, p=[0.7, 0.3])
    
    df = pd.DataFrame({
        'PatientID': range(1, num_patients+1),
        'Gender': genders,
        'Age': ages,
        'Disease': diseases,
        'LengthOfStay': los,
        'Severity': severity,
        'AdmissionDate': admission_dates,
        'SalineBottles': saline_bottles,
        'DialysisMachines': dialysis_machines,
        'OxygenMasks': oxygen_masks
    })
    return df

# Load and preprocess data
def load_and_preprocess_data():
    df = create_artificial_data()
    # Handle missing values (though artificial data has none)
    df.fillna({
        'Age': df['Age'].median(),
        'Disease': 'Unknown',
        'LengthOfStay': df['LengthOfStay'].median()
    }, inplace=True)
    # Feature engineering
    df['AgeGroup'] = pd.cut(df['Age'], bins=[0, 18, 35, 50, 65, 100], 
                           labels=['Child', 'Young Adult', 'Adult', 'Senior', 'Elderly'])
    # Encode categorical variables
    label_encoders = {}
    categorical_cols = ['Gender', 'Disease', 'AgeGroup']
    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        label_encoders[col] = le
    # Create admission hour feature
    df['AdmissionHour'] = df['AdmissionDate'].dt.hour
    df['AdmissionMonth'] = df['AdmissionDate'].dt.month
    return df, label_encoders

# Display sample dataset with decoded values
def display_sample_data(df, label_encoders, n=10):
    st.subheader("Sample Patient Records")
    sample = df.head(n).copy()
    # Decode categorical values
    sample['Gender'] = label_encoders['Gender'].inverse_transform(sample['Gender'])
    sample['Disease'] = label_encoders['Disease'].inverse_transform(sample['Disease'])
    sample['AgeGroup'] = label_encoders['AgeGroup'].inverse_transform(sample['AgeGroup'])
    # Format dates
    sample['AdmissionDate'] = sample['AdmissionDate'].dt.strftime('%Y-%m-%d %H:%M')
    st.dataframe(sample[['PatientID', 'Gender', 'Age', 'AgeGroup', 'Disease', 
                        'Severity', 'LengthOfStay', 'AdmissionDate', 'SalineBottles', 
                        'DialysisMachines', 'OxygenMasks']])

# Descriptive Analytics with Visualizations
def perform_descriptive_analytics(df, label_encoders):
    st.header("📊 Descriptive Analytics")
    # Admission Time Analysis
    st.subheader("Admission Patterns")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Admissions by Hour of Day**")
        hourly = df['AdmissionHour'].value_counts().sort_index()
        fig, ax = plt.subplots(figsize=(8, 4))
        bars = ax.bar(hourly.index, hourly.values, color='teal')
        ax.set_title('Admissions by Hour of Day')
        ax.set_xlabel('Hour of Day (0 = Midnight)')
        ax.set_ylabel('Number of Admissions')
        ax.grid(axis='y', alpha=0.3)
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height, f'{height}', ha='center', va='bottom', fontsize=9)
        st.pyplot(fig)
    
    with col2:
        st.markdown("**Admissions by Month**")
        monthly = df['AdmissionMonth'].value_counts().sort_index()
        fig, ax = plt.subplots(figsize=(8, 4))
        bars = ax.bar(monthly.index, monthly.values, color='steelblue')
        ax.set_title('Admissions by Month')
        ax.set_xlabel('Month')
        ax.set_ylabel('Number of Admissions')
        ax.set_xticks(range(1, 13), ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
                                    'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'])
        ax.grid(axis='y', alpha=0.3)
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height, f'{height}', ha='center', va='bottom', fontsize=9)
        st.pyplot(fig)

    # Patient Demographics
    st.subheader("Patient Demographics")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Patient Age Distribution**")
        age_groups = [label_encoders['AgeGroup'].inverse_transform([x])[0] 
                     for x in sorted(df['AgeGroup'].unique())]
        age_counts = df['AgeGroup'].value_counts().sort_index()
        fig, ax = plt.subplots(figsize=(8, 4))
        bars = ax.bar(age_groups, age_counts.values, color='darkorange')
        ax.set_title('Patient Age Distribution')
        ax.set_xlabel('Age Group')
        ax.set_ylabel('Number of Patients')
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height, f'{height}', ha='center', va='bottom', fontsize=9)
        st.pyplot(fig)
    
    with col2:
        st.markdown("**Patient Gender Distribution**")
        gender_labels = label_encoders['Gender'].classes_
        gender_counts = df['Gender'].value_counts()
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.pie(gender_counts, labels=gender_labels, autopct='%1.1f%%',
               colors=['lightblue', 'lightpink'], startangle=90)
        ax.set_title('Patient Gender Distribution')
        st.pyplot(fig)

    # Clinical Characteristics
    st.subheader("Clinical Characteristics")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Disease Prevalence**")
        disease_counts = df['Disease'].value_counts()
        diseases = [label_encoders['Disease'].inverse_transform([x])[0] 
                   for x in disease_counts.index]
        fig, ax = plt.subplots(figsize=(8, 4))
        bars = ax.bar(diseases, disease_counts.values, color='mediumseagreen')
        ax.set_title('Disease Prevalence')
        ax.set_xlabel('Disease Type')
        ax.set_ylabel('Number of Cases')
        ax.tick_params(axis='x', rotation=45)
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height, f'{height}', ha='center', va='bottom', fontsize=9)
        st.pyplot(fig)
    
    with col2:
        st.markdown("**Length of Stay Distribution**")
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.histplot(df['LengthOfStay'], bins=30, kde=True, color='purple', ax=ax)
        ax.set_title('Length of Stay Distribution')
        ax.set_xlabel('Days in Hospital')
        ax.set_ylabel('Number of Patients')
        st.pyplot(fig)

# Predictive Analytics
def perform_predictive_analytics(df, label_encoders):
    st.header("🔮 Predictive Analytics")
    X = df[['Gender', 'Age', 'Disease', 'Severity']]
    y_los = df['LengthOfStay']
    y_severity = df['Severity']
    # Split data
    X_train, X_test, y_los_train, y_los_test = train_test_split(X, y_los, test_size=0.2, random_state=42)
    _, _, y_severity_train, y_severity_test = train_test_split(X, y_severity, test_size=0.2, random_state=42)
    
    # Model 1: Predict Length of Stay
    st.subheader("Length of Stay Prediction")
    los_model = RandomForestRegressor(n_estimators=100, random_state=42)
    los_model.fit(X_train, y_los_train)
    los_pred = los_model.predict(X_test)
    mae = mean_absolute_error(y_los_test, los_pred)
    st.write(f"Mean Absolute Error: **{mae:.2f} days**")
    
    # Feature importance
    fig, ax = plt.subplots(figsize=(10, 5))
    importances = pd.Series(los_model.feature_importances_, index=X.columns)
    importances.sort_values().plot(kind='barh', color='darkcyan', ax=ax)
    ax.set_title('Feature Importance for Length of Stay Prediction')
    st.pyplot(fig)
    
    # Model 2: Predict Readmission Risk
    st.subheader("Readmission Risk Prediction")
    df['ReadmissionRisk'] = np.where((df['Disease'] >= 2) & (df['Age'] > 50) & 
                                    (df['LengthOfStay'] > 7), 1, 0)
    y_readmit = df['ReadmissionRisk']
    _, _, y_readmit_train, y_readmit_test = train_test_split(X, y_readmit, test_size=0.2, random_state=42)
    readmit_model = RandomForestClassifier(n_estimators=100, random_state=42)
    readmit_model.fit(X_train, y_readmit_train)
    readmit_pred = readmit_model.predict(X_test)
    accuracy = accuracy_score(y_readmit_test, readmit_pred)
    st.write(f"Accuracy: **{accuracy:.2%}**")
    
    # Classification Report
    report = pd.DataFrame(classification_report(y_readmit_test, readmit_pred, output_dict=True)).T
    st.dataframe(report)
    
    # Confusion Matrix
    fig, ax = plt.subplots(figsize=(6, 6))
    cm = pd.crosstab(y_readmit_test, readmit_pred, rownames=['Actual'], colnames=['Predicted'])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, ax=ax)
    ax.set_title('Readmission Risk Prediction Confusion Matrix')
    st.pyplot(fig)
    
    return los_model, readmit_model

def predict_future_resources_prophet(df, label_encoders, months_to_predict=3):
    st.header("🔮 Future Resource Demand Prediction (Upcoming 3 Months)")
    
    # 1. Prepare data
    try:
        df['AdmissionDate'] = pd.to_datetime(df['AdmissionDate'])
        df['AdmissionMonthYear'] = df['AdmissionDate'].dt.to_period('M')
    except Exception as e:
        st.error(f"Date processing failed: {str(e)}")
        return
    
    # 2. Check data sufficiency
    if df['AdmissionMonthYear'].nunique() < 3:
        st.warning("Need at least 3 months of historical data for forecasting.")
        return
    
    # 3. Aggregate resource usage monthly
    monthly_data = df.groupby('AdmissionMonthYear').agg({
        'SalineBottles': 'sum',
        'DialysisMachines': 'sum',
        'OxygenMasks': 'sum',
        'PatientID': 'count'
    }).reset_index()
    
    monthly_data['AdmissionMonthYear'] = monthly_data['AdmissionMonthYear'].dt.to_timestamp()
    
    # 4. Setup plotting
    fig, axes = plt.subplots(2, 2, figsize=(18, 12))
    plt.suptitle('Resource Usage Trends and Forecasts (Prophet)', y=1.02)

    resources = ['SalineBottles', 'DialysisMachines', 'OxygenMasks', 'PatientID']
    predictions = {}

    for i, resource in enumerate(resources):
        ax = axes[i//2, i%2]
        
        # Prepare data for Prophet
        ts_data = monthly_data[['AdmissionMonthYear', resource]].rename(columns={
            'AdmissionMonthYear': 'ds',
            resource: 'y'
        })
        
        try:
            # Initialize and train Prophet model
            model = Prophet()
            model.fit(ts_data)

            # Create future dates
            future = model.make_future_dataframe(periods=months_to_predict, freq='M')
            
            # Make forecast
            forecast = model.predict(future)
            
            # Plot historical + forecast
            model.plot(forecast, ax=ax)
            ax.set_title(resource)
            
            # Save forecast value for next month
            next_month_forecast = forecast.iloc[-months_to_predict]['yhat']
            predictions[resource] = {'forecast': next_month_forecast}
        
        except Exception as e:
            st.warning(f"Couldn't generate forecast for {resource}: {str(e)}")
            continue
    
    plt.tight_layout()
    st.pyplot(fig)
    
    # 5. Display results
    if predictions:
        st.subheader("📋 Forecast Summary")
        forecast_df = pd.DataFrame({
            'Resource': list(predictions.keys()),
            'Next Month Estimate': [int(p['forecast']) for p in predictions.values()]
        })
        st.dataframe(forecast_df)
    else:
        st.warning("No forecasts could be generated.")
    
    # Rest of the function remains the same as provided earlier...
    # [Include all the code from the predict_future_resources function here]

# Generate Insights and Recommendations
def generate_recommendations(df, label_encoders, los_model, readmit_model):
    st.header("💡 Insights & Recommendations")
    insights = []
    # Peak admission times
    peak_hour = df['AdmissionHour'].value_counts().idxmax()
    insights.append(f"**Peak Admission Time:** Highest patient volume occurs at {peak_hour}:00. "
                   f"Recommend increasing staff during {peak_hour-1}:00-{peak_hour+1}:00 window.")
    
    # High-risk patient groups
    elderly_code = label_encoders['AgeGroup'].transform(['Elderly'])[0]
    elderly_patients = df[df['AgeGroup'] == elderly_code]
    if len(elderly_patients) > 0:
        avg_los_elderly = elderly_patients['LengthOfStay'].mean()
        insights.append(f"**Elderly Patients:** Average stay of {avg_los_elderly:.1f} days (vs overall {df['LengthOfStay'].mean():.1f}). "
                       "Consider specialized geriatric care units.")
    
    # Disease-specific insights
    disease_los = df.groupby('Disease')['LengthOfStay'].mean()
    longest_stay_disease = label_encoders['Disease'].inverse_transform([disease_los.idxmax()])[0]
    insights.append(f"**Disease Management:** '{longest_stay_disease}' cases have the longest average stay ({disease_los.max():.1f} days). "
                   "Allocate additional resources for these patients.")
    
    # Predictive model example
    sample_patient = pd.DataFrame({
        'Gender': [label_encoders['Gender'].transform(['Female'])[0]],
        'Age': [72],
        'Disease': [label_encoders['Disease'].transform(['Cardiac'])[0]],
        'Severity': [3]
    })
    pred_los = los_model.predict(sample_patient)[0]
    pred_readmit = readmit_model.predict_proba(sample_patient)[0][1]
    insights.append("**Predictive Example:** 72-year-old female cardiac patient (severity 3):")
    insights.append(f"&nbsp;&nbsp;- Predicted length of stay: {pred_los:.1f} days")
    insights.append(f"&nbsp;&nbsp;- Readmission risk probability: {pred_readmit:.1%}")
    insights.append("&nbsp;&nbsp;- *Recommendation:* Extended cardiac monitoring and discharge planning")
    
    # Display insights
    for item in insights:
        st.markdown(item)

# Main Execution
def main():
    st.title("🏥 Hospital Resource Optimization System")
    st.sidebar.title("Navigation")
    menu = st.sidebar.selectbox("Select a Section", ["Overview", "Data Exploration", "Descriptive Analytics", 
                                                    "Predictive Analytics", "Future Resource Prediction", "Insights & Recommendations"])
    
    # Load Data
    patient_data, label_encoders = load_and_preprocess_data()
    
    if menu == "Overview":
        st.markdown("""
        ### Welcome to the Hospital Resource Optimization System!
        This application provides tools for analyzing hospital resource allocation and optimizing patient care.
        - **Data Exploration**: Explore sample patient records.
        - **Descriptive Analytics**: Visualize admission patterns, demographics, and clinical characteristics.
        - **Predictive Analytics**: Predict length of stay and readmission risk.
        - **Future Resource Prediction**- Resource Usage Prediction.
        - **Insights & Recommendations**: Get actionable insights for resource management.
        """)
    
    elif menu == "Data Exploration":
        st.header("🔍 Data Exploration")
        display_sample_data(patient_data, label_encoders)
    
    elif menu == "Descriptive Analytics":
        perform_descriptive_analytics(patient_data, label_encoders)
    
    elif menu == "Predictive Analytics":
        los_model, readmit_model = perform_predictive_analytics(patient_data, label_encoders)
        st.session_state['los_model'] = los_model
        st.session_state['readmit_model'] = readmit_model
    
        # Add this new condition with the others
    elif menu == "Future Resource Prediction":
        predictions = predict_future_resources_prophet(patient_data, label_encoders)
        st.session_state['resource_predictions'] = predictions
    
    elif menu == "Insights & Recommendations":
        if 'los_model' not in st.session_state or 'readmit_model' not in st.session_state:
            st.warning("Please run the Predictive Analytics section first to generate models.")
        else:
            generate_recommendations(patient_data, label_encoders, 
                                     st.session_state['los_model'], st.session_state['readmit_model'])
            
            # Add this block to include future predictions in insights
            # if 'resource_predictions' in st.session_state:
            #     st.subheader("Future Resource Insights")
            #     if 'PatientID' in st.session_state['resource_predictions']:
            #         patient_forecast = st.session_state['resource_predictions']['PatientID']['forecast']
            #         avg_patients = patient_forecast.mean()
            #         st.markdown(f"**Patient Volume:** Expect an average of **{int(round(avg_patients))} patients** "
            #                    "monthly over the next 3 months. Plan staffing and resources accordingly.")

# Run the app
if __name__ == "__main__":
    main()