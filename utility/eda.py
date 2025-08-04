import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import scipy.stats as stats
import scipy.stats as ss
import numpy as np


@staticmethod
def cramers_v(confusion_matrix):
    chi2 = ss.chi2_contingency(confusion_matrix)[0]
    n = confusion_matrix.to_numpy().sum()
    phi2 = chi2 / n
    r, k = confusion_matrix.shape
    phi2corr = max(0, phi2 - ((k - 1)*(r - 1))/(n - 1))  # this now works
    rcorr = r - ((r - 1)**2)/(n - 1)
    kcorr = k - ((k - 1)**2)/(n - 1)
    return np.sqrt(phi2corr / min((kcorr - 1), (rcorr - 1)))



class EDA:
    def __init__(self, df):
        self.df = df

    def basic_info(self):
        """ Basic Data Overview """
        st.subheader("📋 Basic Data Overview")
        st.write("This dataset contains patient appointment records with various features to predict no-shows.")
        st.subheader("🧼 Basic Data Snapshot")
        st.write("Here's a preview of the dataset after preprocessing and feature engineering:")
        st.dataframe(self.df.head())

        st.subheader("🧾 Data Summary")
        st.write(f"🔢 Rows: {self.df.shape[0]}, Columns: {self.df.shape[1]}")

        if st.checkbox("Show column data types"):
            st.write(self.df.dtypes)

        if st.checkbox("Show missing values count"):
            st.write(self.df.isnull().sum())

    def derived_columns_explained(self):
        st.subheader("🧮 Derived Columns Explanation")
        st.markdown("""
        The following columns were derived during preprocessing to enhance predictive performance:

        - `AppointmentHour`: Hour of the appointment time.
        - `WaitingTime`: Days between scheduling and appointment.
        - `num_previous_appointments`: Count of previous appointments for the patient.
        - `had_previous_no_show`: Whether patient has missed any past appointments.
        - `AgeGroup_*`: Age grouped into logical bands for clearer trend detection.
        - `AppointmentDayOfWeek_*`: Day of week dummies (from appointment date).
        """)

        if st.checkbox("Show full column list"):
            st.write(self.df.columns.tolist())

    def target_distribution(self):
        """ Target Variable Distribution """
        st.subheader("🎯 Patient Show-Up vs No-Show Distribution")
        st.markdown("""
        The target variable `No-show` indicates whether a patient showed up for their appointment.
        - **Yes**: Patient did not show up
        - **No**: Patient showed up
        """)

        show_dist = self.df['No-show'].value_counts().reset_index()
        show_dist.columns = ['ShowStatus', 'Count']
        show_dist['Percentage'] = 100 * show_dist['Count'] / show_dist['Count'].sum()

        col1, col2 = st.columns(2)

        with col1:
            fig_count = px.bar(
                show_dist,
                x='ShowStatus',
                y='Count',
                color='ShowStatus',
                text='Count',
                title="Count of No-Show vs Show-Up",
                color_discrete_map={'No': 'green', 'Yes': 'red'}
            )
            st.plotly_chart(fig_count, use_container_width=True)

        with col2:
            fig_pie = px.pie(
                show_dist,
                names='ShowStatus',
                values='Count',
                title="Proportion of No-Shows",
                color='ShowStatus',
                color_discrete_map={'No': 'green', 'Yes': 'red'}
            )
            st.plotly_chart(fig_pie, use_container_width=True)

        st.markdown("""
        🔍 **Observation**: The dataset is highly imbalanced — the majority of patients **show up** for their appointments.
        This imbalance can affect model performance, so techniques like oversampling or using appropriate metrics will be important during modeling.
        """)
# -----------------------------------------------------------------------------------------
    def plot_no_show_by_gender(self):
        """ Noshow Distribution by gender"""
        st.subheader("👨‍⚕️ No-Show Distribution by Gender")
        st.markdown("""
        Analyzing the number of appointments and no-show for each gender can reveal trends in patient behavior.""")
        gender_df = self.df.groupby(['Gender', 'No-show']).size().reset_index(name='Count')
        pivot = gender_df.pivot(index='Gender', columns='No-show', values='Count').fillna(0)
        pivot['Total'] = pivot['no'] + pivot['yes']
        pivot['No-show Rate'] = pivot['yes'] / pivot['Total']

        # Bar chart for total appointments and no-show rate
        gender_bar = go.Figure()
        gender_bar.add_trace(go.Bar(
            x=pivot.index,
            y=pivot['Total'],
            name='Total Appointments',
            marker_color='lightblue'
        ))
        gender_bar.add_trace(go.Bar(
            x=pivot.index,
            y=pivot['yes'],
            name='No-shows',
            marker_color='crimson'
        ))
        gender_bar.update_layout(
            title='Appointments & No-shows by Gender',
            barmode='group',
            yaxis_title='Count'
        )
        st.plotly_chart(gender_bar, use_container_width=True)

        # Pie chart for overall gender distribution
        gender_counts = self.df['Gender'].value_counts().reset_index()
        gender_counts.columns = ['Gender', 'Count']
        gender_pie = px.pie(
            gender_counts,
            names='Gender',
            values='Count',
            title='Gender Distribution of Patients',
            color_discrete_map={'F': 'pink', 'M': 'lightblue'}
        )
        st.plotly_chart(gender_pie, use_container_width=True)

    # -----------------------------------------------------------------------------------------
    def plot_waiting_time_impact(self):
        st.subheader("⏳ Impact of Waiting Time on No-Show Rates")
        st.markdown("""
        Analyzing how the waiting time (in days) affects the likelihood of a patient showing up for their appointment.
        This can help identify optimal scheduling practices and patient engagement strategies.
        """)
        # Define buckets for non-negative waiting times
        bins = [0, 2, 6, 13, 29, 90, 365]
        labels = ['1-2 Days', '3-6 Days', '1 Week+', '2-4 Weeks', '1-3 Months', '3+ Months']

        self.df['WaitingBucket'] = pd.cut(self.df['WaitingTime'], bins=bins, labels=labels, right=True)

        # Histogram of waiting times
        hist = px.histogram(
            self.df,
            x='WaitingTime',
            nbins=50,
            title='Distribution of Waiting Time (in Days)',
            color_discrete_sequence=['#636EFA']
        )

        # No-show vs Show-up percentages by bucket
        bucket_df = self.df.groupby(['WaitingBucket', 'No-show']).size().reset_index(name='Count')
        pivot = bucket_df.pivot(index='WaitingBucket', columns='No-show', values='Count').fillna(0)
        pivot['Total'] = pivot['no'] + pivot['yes']
        pivot['Show-up %'] = pivot['no'] / pivot['Total']
        pivot['No-show %'] = pivot['yes'] / pivot['Total']
        pivot = pivot.sort_index()

        bar = go.Figure()
        bar.add_trace(go.Bar(
            x=pivot.index,
            y=pivot['Show-up %'],
            name='Show-up %',
            marker_color='seagreen'
        ))
        bar.add_trace(go.Bar(
            x=pivot.index,
            y=pivot['No-show %'],
            name='No-show %',
            marker_color='indianred'
        ))
        bar.update_layout(
            title='Show-up vs No-show Rate by Waiting Time Bucket',
            yaxis=dict(title='Percentage'),
            barmode='group'
        )

        st.plotly_chart(hist, use_container_width=True)
        st.plotly_chart(bar, use_container_width=True)

    # -----------------------------------------------------------------------------------------
    def daily_appointments_over_time(self):
        """ Daily Appointments and No-Shows Over Time """
        st.subheader("📅 Daily Appointments and No-Shows Over Time")
        st.markdown("""
        Analyzing how the number of appointments and no-shows varies over time can reveal trends and seasonal patterns.
        This can help in resource planning and patient engagement strategies.
        """)
        # Group by date and no-show
        daily_counts = self.df.groupby(['AppointmentDay', 'No-show']).size().unstack(fill_value=0)

        # Create line plot
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=daily_counts.index, y=daily_counts['no'], mode='lines', name='Showed Up'))
        fig.add_trace(go.Scatter(x=daily_counts.index, y=daily_counts['yes'], mode='lines', name='No-show'))

        fig.update_layout(title='📅 Daily Appointments and No-Shows Over Time (Line Chart)',
                        xaxis_title='Date',
                        yaxis_title='Number of Appointments',
                        template='plotly_white')

        st.plotly_chart(fig, use_container_width=True)

        # for stacking bar chart ---------------------
        # Create a daily summary
        daily_summary = self.df.groupby(['AppointmentDay', 'No-show']).size().reset_index(name='Count')

        # Pivot so we have columns: AppointmentDay, Showed Up, No-Show
        daily_pivot = daily_summary.pivot(index='AppointmentDay', columns='No-show', values='Count').fillna(0)
        daily_pivot.columns = ['Showed Up', 'No-Show']
        daily_pivot = daily_pivot.reset_index()

        # Sort by date
        daily_pivot = daily_pivot.sort_values(by='AppointmentDay')
        
        # Plot
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=daily_pivot['AppointmentDay'],
            y=daily_pivot['Showed Up'],
            name='Showed Up',
            marker_color='green'
        ))
        fig.add_trace(go.Bar(
            x=daily_pivot['AppointmentDay'],
            y=daily_pivot['No-Show'],
            name='No-Show',
            marker_color='red'
        ))

        fig.update_layout(
            barmode='stack',
            title='Daily Appointments and No-Shows Over Time (Bar Chart)',
            xaxis_title='Appointment Date',
            yaxis_title='Number of Appointments',
            legend_title='Status',
            xaxis_tickformat='%b %d',
            height=500
        )
        st.plotly_chart(fig, use_container_width=True)
        # --------------------------------------------

    # -----------------------------------------------------------------------------------------
    def appointments_by_weekday(self):
        """ Total Appointments by Weekday """
        st.subheader("📅 Total Appointments by Weekday")
        st.markdown("""
        Analyzing the number of appointments scheduled on each day of the week can help identify trends in patient behavior.
        This can inform scheduling practices and resource allocation.
        """)
        weekday_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        weekday_counts = self.df['AppointmentDayOfWeek'].value_counts().reindex(weekday_order)

        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=weekday_counts.index,
            y=weekday_counts.values,
            marker_color='teal'
        ))

        fig.update_layout(
            title="📅 Total Appointments by Weekday",
            xaxis_title="Day of the Week",
            yaxis_title="Number of Appointments",
            template="plotly_white"
        )

        st.plotly_chart(fig, use_container_width=True)
# -----------------------------------------------------------------------------------------        

    def no_show_rate_by_weekday(self):
        """ No-Show Rate by Weekday """
        st.subheader("📊 No-Show Rate by Day of the Week")
        st.markdown("""
        Analyzing no-show rates by day of the week can help identify patterns in patient behavior.
        This can inform scheduling practices and patient communication strategies.
        """)
        weekday_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']

        # Calculate no-show rate per weekday
        weekday_group = self.df.groupby('AppointmentDayOfWeek')['No-show'].value_counts(normalize=True).unstack().fillna(0)
        weekday_group = weekday_group.reindex(weekday_order)

        # Create grouped bar chart
        fig = go.Figure()
        fig.add_trace(go.Bar(x=weekday_group.index, y=weekday_group['no'], name='Showed Up'))
        fig.add_trace(go.Bar(x=weekday_group.index, y=weekday_group['yes'], name='No-show'))

        fig.update_layout(title='📊 No-Show Rate by Day of the Week',
                        xaxis_title='Day of the Week',
                        yaxis_title='Proportion of Appointments',
                        barmode='stack',
                        template='plotly_white')

        st.plotly_chart(fig, use_container_width=True)

# -----------------------------------------------------------------------------------------
    def age_distribution(self):
        """ Age Distribution of Patients """
        st.subheader("👶 Age Distribution of Patients")
        st.markdown("""
        Understanding the age distribution helps identify which age groups are more likely to miss appointments.
        This can inform targeted interventions and communication strategies.
        """)
        fig = px.histogram(
            self.df,
            x='Age',
            nbins=30,
            title='Age Distribution of Patients',
            color_discrete_sequence=['#EF553B']
        )
        st.plotly_chart(fig, use_container_width=True)

# -----------------------------------------------------------------------------------------
    def plot_age_noshow_rate(self):
        """ No-Show Rate by Age Group """
        st.subheader("👵 No-Show Rate by Age Group")
        st.markdown("""
        Analyzing no-show rates by age group can help identify trends in patient behavior.
        This can inform targeted interventions and communication strategies.
        """)
        # Define custom age group order
        age_order = ['Child', 'Teen', 'Young Adult', 'Adult', 'Senior']

        # Ensure AgeGroup is ordered correctly
        self.df['AgeGroup'] = self.df['AgeGroup'].astype(pd.CategoricalDtype(categories=age_order, ordered=True))

        grouped = self.df.groupby('AgeGroup')['No-show'].value_counts(normalize=True).unstack().fillna(0)
        grouped = grouped.rename(columns={'no': 'Showed Up', 'yes': 'No-Show'})

        fig = go.Figure()
        fig.add_trace(go.Bar(name='No-Show Rate', x=grouped.index, y=grouped['No-Show'], marker_color='crimson'))
        fig.add_trace(go.Bar(name='Show-Up Rate', x=grouped.index, y=grouped['Showed Up'], marker_color='mediumseagreen'))

        fig.update_layout(
            title='📊 Appointment Outcome by Age Group',
            xaxis_title='Age Group',
            yaxis_title='Proportion',
            barmode='stack',
            template='plotly_white'
        )

        st.plotly_chart(fig, use_container_width=True)

    # -----------------------------------------------------------------------------------------
    def plot_chronic_conditions(self):
        """ No-Show Rate by Chronic Conditions """
        st.subheader("🩺 No-Show Rate by Chronic Conditions")
        st.markdown("""
        Analyzing how chronic conditions affect no-show rates can help identify high-risk patient groups.
        This can inform targeted interventions and communication strategies.
        """)
        chronic_cols = ['Hipertension', 'Diabetes', 'Alcoholism', 'Handcap']
        condition_names = []
        rates_yes = []
        rates_no = []

        for col in chronic_cols:
            condition_yes = self.df[self.df[col] == 1]['No-show'].value_counts(normalize=True).to_dict()
            condition_no = self.df[self.df[col] == 0]['No-show'].value_counts(normalize=True).to_dict()

            no_show_rate_yes = condition_yes.get('yes', 0)
            no_show_rate_no = condition_no.get('yes', 0)

            condition_names.append(col)
            rates_yes.append(no_show_rate_yes)
            rates_no.append(no_show_rate_no)

        fig = go.Figure()
        fig.add_trace(go.Bar(name='Has Condition', x=condition_names, y=rates_yes, marker_color='crimson'))
        fig.add_trace(go.Bar(name='No Condition', x=condition_names, y=rates_no, marker_color='mediumseagreen'))

        fig.update_layout(
            title='🩺 No-Show Rate by Chronic Condition',
            xaxis_title='Chronic Condition',
            yaxis_title='No-Show Rate',
            barmode='group',
            template='plotly_white'
        )

        st.plotly_chart(fig, use_container_width=True)
    
    # -----------------------------------------------------------------------------------------
    def plot_top_neighborhoods_by_noshow(self):
        """ Top 20 Neighborhoods by No-Show Rate """
        st.subheader("📍 Top 20 Neighborhoods by No-Show Rate")
        st.markdown("""
        Analyzing no-show rates by neighborhood can help identify areas with higher patient engagement challenges.
        This can inform targeted outreach and resource allocation strategies.
        """)

        df_copy = self.df.copy()

        # Group by neighborhood and calculate no-show rate
        grouped = df_copy.groupby('Neighbourhood')['No-show'].value_counts(normalize=True).unstack().fillna(0)

        noshow_rates = grouped['yes'].sort_values(ascending=False).head(20)

        fig = px.bar(
            noshow_rates,
            x=noshow_rates.index,
            y=noshow_rates.values,
            labels={'x': 'Neighborhood', 'y': 'No-Show Rate'},
            title='Top 20 Neighborhoods by No-Show Rate',
            text=noshow_rates.values,
            color=noshow_rates.values,
            color_continuous_scale='Reds'
        )
        fig.update_traces(texttemplate='%{text:.2%}', textposition='outside')
        fig.update_layout(xaxis_tickangle=-45, yaxis_tickformat='.0%', coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)
    # -----------------------------------------------------------------------------------------

    def plot_scholarship_noshow(self):
        """ No-Show Rate by Scholarship Status """
        st.subheader("🎓 No-Show Rate by Scholarship Status")
        st.markdown("""
        Analyzing how scholarship status affects no-show rates can help identify trends in patient behavior.
        This can inform targeted interventions and communication strategies.
        """)

        df_copy = self.df.copy()

        grouped = df_copy.groupby('Scholarship')['No-show'].value_counts(normalize=True).unstack().fillna(0)

        noshow_rates = grouped['yes']
        labels = ['No Scholarship', 'Scholarship']  # Corresponds to 0 and 1

        fig = px.bar(
            x=labels,
            y=noshow_rates.values,
            color=noshow_rates.values,
            labels={'x': 'Scholarship Status', 'y': 'No-Show Rate'},
            title='No-Show Rate by Scholarship Status',
            text=noshow_rates.values,
            color_continuous_scale='Reds'
        )
        fig.update_traces(texttemplate='%{text:.2%}', textposition='outside')
        fig.update_layout(yaxis_tickformat='.0%', coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    # -----------------------------------------------------------------------------------------
    def plot_sms_effectiveness(self):
        """ No-Show Rate by SMS Reminder """
        st.subheader("📩 No-Show Rate by SMS Reminder")
        st.markdown("""
        Analyzing the impact of SMS reminders on no-show rates can help evaluate the effectiveness of patient communication strategies.
        This can inform future engagement practices and resource allocation.
        """)

        df_copy = self.df.copy()

        grouped = df_copy.groupby('SMS_received')['No-show'].value_counts(normalize=True).unstack().fillna(0)

        noshow_rates = grouped['yes']
        labels = ['No SMS Sent', 'SMS Sent']  # 0, 1

        fig = px.bar(
            x=labels,
            y=noshow_rates.values,
            text=noshow_rates.values,
            color=noshow_rates.values,
            color_continuous_scale='Reds',
            labels={'x': 'SMS Reminder Received', 'y': 'No-Show Rate'},
            title='Impact of SMS Reminders on No-Show Rate'
        )
        fig.update_traces(texttemplate='%{text:.2%}', textposition='outside')
        fig.update_layout(yaxis_tickformat='.0%', coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    # -----------------------------------------------------------------------------------------

    def plot_feature_correlation(self):
        st.subheader("📊 Feature Influence Summary: Correlation with No-Show")
        st.markdown("""
        Analyzing the correlation of various features with the no-show target variable can help identify which factors most influence patient behavior.
        This can inform feature selection and model input for predictive modeling.
        """)

        df = self.df.copy()
        df['No-show'] = df['No-show'].map({'yes': 1, 'no': 0})

        # Only include selected important features
        selected_features = [
            'Gender', 'Age', 'Neighbourhood', 'Scholarship',
            'Hipertension', 'Diabetes', 'Alcoholism', 'Handcap',
            'SMS_received', 'WaitingTime',
            'num_previous_appointments', 'num_previous_no_shows', 'had_previous_no_show'
        ]

        corr_dict = {}

        for col in selected_features:
            if col == 'Neighbourhood':
                # Encode neighbourhood for correlation
                corr = df['No-show'].corr(df[col].astype('category').cat.codes)
            elif df[col].dtype in ['int64', 'float64']:
                corr = df['No-show'].corr(df[col])
            else:
                corr = df['No-show'].corr(df[col].astype('category').cat.codes)
            corr_dict[col] = abs(corr)

        corr_df = pd.DataFrame.from_dict(corr_dict, orient='index', columns=['Correlation'])
        corr_df.sort_values('Correlation', ascending=True, inplace=True)

        fig = px.bar(
            corr_df,
            x='Correlation',
            y=corr_df.index,
            orientation='h',
            title='Feature Correlation with No-Show',
            color='Correlation',
            color_continuous_scale='Purples'
        )
        fig.update_layout(yaxis_title='Feature', xaxis_title='|Correlation| with No-Show')
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("""
        💡 **Interpretation:**
        - Features like **Waiting Time**, **Age**, and **SMS Received** tend to show stronger correlation with no-show behavior.
        - These results give useful direction for **feature selection and model input** in the next phase.
        """)

    # -----------------------------------------------------------------------------------------
    

    def plot_cramers_v(self):
        st.subheader("📐 Cramér’s V Association with No-Show (Categorical Features Only)")

        df = self.df.copy()
        df['No-show'] = df['No-show'].map({'yes': 1, 'no': 0})

        cat_features = [
            'Gender', 'Neighbourhood', 'Scholarship', 'Hipertension',
            'Diabetes', 'Alcoholism', 'Handcap', 'SMS_received',
            'had_previous_no_show'
        ]

        cramers_v_scores = {}

        for col in cat_features:
            confusion_mat = pd.crosstab(df[col], df['No-show'])
            score = cramers_v(confusion_mat)
            cramers_v_scores[col] = score

        cv_df = pd.DataFrame.from_dict(cramers_v_scores, orient='index', columns=["Cramér's V"])
        cv_df = cv_df.sort_values("Cramér's V", ascending=True)

        fig = px.bar(
            cv_df,
            x="Cramér's V",
            y=cv_df.index,
            orientation='h',
            title="Cramér’s V Association with No-Show (Categorical Features)",
            color="Cramér's V",
            color_continuous_scale="Oranges"
        )
        fig.update_layout(xaxis_title="Cramér’s V (0 = No association, 1 = Strong)", yaxis_title="Feature")
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("""
        💬 **Interpretation**:
        - Cramér’s V helps identify categorical features most associated with patient no-shows.
        - Stronger values indicate higher potential predictive power.
        - Particularly useful for features like **Gender**, **Neighbourhood**, **Scholarship**, and **SMS_received**.
        """)
    
    # -----------------------------------------------------------------------------------------
    def plot_patient_segment_radar(self):
        """
        Plots a radar chart comparing patient segments who showed up vs. those who didn't
        based on normalized averages of selected features.
        """
        st.subheader("🧭 Patient Segment Comparison (Radar Chart)")
        st.markdown("""
        This radar chart compares patient segments based on key features to visualize differences between those who showed up and those who didn't.
        It helps identify distinct patient profiles and their characteristics.
        """)
        # Define features to compare
        features = [
            'Age', 'Hipertension', 'Diabetes', 'Scholarship',
            'SMS_received', 'WaitingTime', 'had_previous_no_show'
        ]

        # Compute average per 'No-show' group
        grouped = self.df.groupby('No-show')[features].mean().T

        # Normalize for radar plot scale (0–1)
        grouped_norm = (grouped - grouped.min()) / (grouped.max() - grouped.min())

        # Build radar chart
        fig = go.Figure()
        for col in grouped_norm.columns:
            fig.add_trace(go.Scatterpolar(
                r=grouped_norm[col],
                theta=grouped_norm.index,
                fill='toself',
                name=f"No-show = {col}"
            ))

        fig.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
            showlegend=True,
            height=500,
            title="Patient Segment Radar Comparison"
        )

        st.plotly_chart(fig, use_container_width=True)








    

        





        











    def run_all(self):
        st.title("📊 Exploratory Data Analysis - Patient No-Show")
        self.basic_info()
        self.derived_columns_explained()
        self.target_distribution()
        self.plot_no_show_by_gender()
        self.plot_waiting_time_impact()
        self.daily_appointments_over_time()
        self.appointments_by_weekday()
        self.no_show_rate_by_weekday()
        self.age_distribution()
        self.plot_age_noshow_rate()
        self.plot_chronic_conditions()
        self.plot_top_neighborhoods_by_noshow()
        self.plot_scholarship_noshow()
        self.plot_sms_effectiveness()
        self.plot_feature_correlation()
        self.plot_cramers_v()
        self.plot_patient_segment_radar()

        
        st.success("EDA completed successfully! 🎉")
