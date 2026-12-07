import io
import json
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

st.set_page_config(page_title='Student Performance Analyzer', page_icon='🎓', layout='wide')
st.title('🎓 Student Performance Analyzer')
st.caption('Explore academic results, attendance, subjects and learning-support indicators. All processing is local to this app instance.')

@st.cache_data
def sample_data():
    rng = np.random.default_rng(42)
    n = 350
    classes = rng.choice(['Class A', 'Class B', 'Class C', 'Class D'], n)
    hours = np.clip(rng.normal(4.5, 1.8, n), 0, 10).round(1)
    attendance = np.clip(rng.normal(84, 12, n), 35, 100).round(1)
    math = np.clip(30 + hours * 6 + attendance * .17 + rng.normal(0, 13, n), 0, 100).round(1)
    science = np.clip(25 + hours * 6.5 + attendance * .21 + rng.normal(0, 13, n), 0, 100).round(1)
    english = np.clip(36 + hours * 4.5 + attendance * .19 + rng.normal(0, 12, n), 0, 100).round(1)
    return pd.DataFrame({'student_id': [f'STU-{i:04}' for i in range(1,n+1)], 'class':classes,
                         'study_hours':hours, 'attendance':attendance, 'math':math,
                         'science':science, 'english':english})

@st.cache_data(show_spinner=False)
def load_file(data, name):
    if name.lower().endswith('.csv'):
        return pd.read_csv(io.BytesIO(data))
    return pd.read_excel(io.BytesIO(data))

with st.sidebar:
    st.header('Dataset')
    uploaded = st.file_uploader('Upload CSV or Excel', type=['csv','xlsx'])
    st.caption('No upload? A synthetic sample dataset will be used.')
    st.divider()
    st.header('Analysis settings')
    pass_threshold = st.slider('Pass threshold (%)', 0, 100, 50)
    support_threshold = st.slider('Support review threshold (%)', 0, 100, 50)
    attendance_threshold = st.slider('Low attendance threshold (%)', 0, 100, 75)

try:
    df = load_file(uploaded.getvalue(), uploaded.name) if uploaded else sample_data()
except Exception as exc:
    st.error(f'Unable to read dataset: {exc}')
    st.stop()

if df.empty:
    st.warning('The dataset contains no rows.')
    st.stop()

st.sidebar.subheader('Column mapping')
columns = list(df.columns)
numeric = df.select_dtypes(include='number').columns.tolist()
if not numeric:
    st.error('At least one numeric score column is required.')
    st.stop()

def pick(label, candidates, options, allow_none=False):
    choices = (['(None)'] if allow_none else []) + options
    guess = next((x for x in options if any(k in x.lower() for k in candidates)), None)
    default = guess if guess else choices[0]
    return st.sidebar.selectbox(label, choices, index=choices.index(default))

id_col = pick('Student identifier', ['student_id','student id','name'], columns, True)
class_col = pick('Class / group', ['class','grade','section'], columns, True)
attendance_col = pick('Attendance (%)', ['attendance'], numeric, True)
study_col = pick('Study hours', ['study_hours','study hours'], numeric, True)
score_defaults = [c for c in numeric if c not in {attendance_col, study_col} and any(s in c.lower() for s in ['math','science','english','score','mark','exam','physics','chemistry'])]
score_cols = st.sidebar.multiselect('Subject / score columns', numeric, default=score_defaults or numeric[:1])
if not score_cols:
    st.info('Select at least one numeric score column in the sidebar.')
    st.stop()

working = df.copy()
for c in score_cols:
    working[c] = pd.to_numeric(working[c], errors='coerce')
working['_average_score'] = working[score_cols].mean(axis=1)
working['_passed'] = working['_average_score'] >= pass_threshold
working['_needs_review'] = working['_average_score'] < support_threshold
if attendance_col != '(None)':
    working['_needs_review'] |= pd.to_numeric(working[attendance_col], errors='coerce').lt(attendance_threshold).fillna(False)

if class_col != '(None)':
    choices = sorted(working[class_col].dropna().astype(str).unique())
    selected = st.sidebar.multiselect('Filter groups', choices, default=choices)
    working = working[working[class_col].astype(str).isin(selected)]

if working.empty:
    st.warning('No records match the current filters.')
    st.stop()

valid_scores = working['_average_score'].dropna()
pass_rate = working.loc[working['_average_score'].notna(), '_passed'].mean() * 100 if len(valid_scores) else float('nan')
a,b,c,d = st.columns(4)
a.metric('Students / records', f'{len(working):,}')
b.metric('Average score', f'{valid_scores.mean():.1f}%' if len(valid_scores) else 'N/A')
c.metric('Pass rate', f'{pass_rate:.1f}%' if np.isfinite(pass_rate) else 'N/A')
d.metric('Flagged for review', f'{working["_needs_review"].sum():,}')

overview, subjects, students, prediction, exports = st.tabs(['📊 Overview','📚 Subjects','👥 Students','🧠 Predictive model','📥 Export'])
with overview:
    left,right = st.columns(2)
    with left:
        st.subheader('Average score distribution')
        st.plotly_chart(px.histogram(working, x='_average_score', nbins=20, labels={'_average_score':'Average score (%)'}), use_container_width=True)
    with right:
        st.subheader('Data quality')
        quality = pd.DataFrame({'Column':df.columns, 'Missing':df.isna().sum().values, 'Missing %':(df.isna().mean()*100).round(2).values})
        st.dataframe(quality, use_container_width=True, hide_index=True)
        st.caption(f'Duplicate source rows: {df.duplicated().sum():,}')
    if class_col != '(None)':
        st.subheader('Average performance by group')
        group = working.groupby(class_col, dropna=False)['_average_score'].mean().reset_index()
        st.plotly_chart(px.bar(group, x=class_col, y='_average_score', labels={'_average_score':'Average score (%)'}), use_container_width=True)
    corr_cols = list(dict.fromkeys(score_cols + ([attendance_col] if attendance_col != '(None)' else []) + ([study_col] if study_col != '(None)' else [])))
    if len(corr_cols) > 1:
        st.subheader('Numeric correlation')
        corr = working[corr_cols].apply(pd.to_numeric, errors='coerce').corr()
        st.plotly_chart(px.imshow(corr, text_auto='.2f', zmin=-1, zmax=1, color_continuous_scale='RdBu_r'), use_container_width=True)
with subjects:
    st.subheader('Subject comparison')
    summary = working[score_cols].agg(['count','mean','median','std','min','max']).T.round(2)
    st.dataframe(summary, use_container_width=True)
    st.plotly_chart(px.bar(x=summary.index, y=summary['mean'], labels={'x':'Subject','y':'Average score (%)'}), use_container_width=True)
    subject = st.selectbox('Inspect subject', score_cols)
    st.plotly_chart(px.box(working, y=subject, points='outliers'), use_container_width=True)
    if study_col != '(None)':
        st.subheader('Study time and performance')
        st.plotly_chart(px.scatter(working, x=study_col, y=subject, hover_data=[id_col] if id_col != '(None)' else None), use_container_width=True)
with students:
    st.subheader('Student records')
    show = ([id_col] if id_col != '(None)' else []) + ([class_col] if class_col != '(None)' else []) + score_cols + ['_average_score','_passed','_needs_review']
    show = list(dict.fromkeys(show))
    st.dataframe(working[show].sort_values('_average_score', ascending=False), use_container_width=True, hide_index=True)
    st.subheader('Students flagged for support review')
    st.caption('Flags are screening aids, not diagnoses or judgments of ability. Verify context before acting.')
    st.dataframe(working.loc[working['_needs_review'], show], use_container_width=True, hide_index=True)
with prediction:
    st.subheader('Experimental score prediction')
    st.warning('Educational demonstration only. Do not use model predictions for admissions, grading, or consequential student decisions.')
    st.caption('This predicts the selected score from other available columns, using a held-out test split. Avoid using leaked or post-outcome features.')
    target = st.selectbox('Prediction target', score_cols)
    candidate_features = [col for col in working.columns if col not in score_cols + ['_average_score','_passed','_needs_review', target] and col != id_col]
    defaults = [col for col in [study_col, attendance_col, class_col] if col in candidate_features]
    features = st.multiselect('Predictor columns', candidate_features, default=defaults)
    if st.button('Train and evaluate model', type='primary'):
        if not features:
            st.error('Select at least one predictor.')
        else:
            data = working[features+[target]].dropna(subset=[target]).copy()
            if len(data) < 20:
                st.error('At least 20 rows with a target score are required.')
            else:
                X, y = data[features], data[target]
                nums = X.select_dtypes(include='number').columns.tolist()
                cats = [col for col in features if col not in nums]
                transformers = []
                if nums: transformers.append(('numeric', SimpleImputer(strategy='median'), nums))
                if cats: transformers.append(('categorical', Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('encode',OneHotEncoder(handle_unknown='ignore'))]), cats))
                model = Pipeline([('preprocess',ColumnTransformer(transformers)),('regressor',RandomForestRegressor(n_estimators=100,random_state=42,min_samples_leaf=2))])
                X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=.25,random_state=42)
                try:
                    model.fit(X_train,y_train)
                    pred = model.predict(X_test)
                    st.metric('Test MAE (score points)',f'{mean_absolute_error(y_test,pred):.2f}')
                    st.metric('Test R²',f'{r2_score(y_test,pred):.3f}')
                    st.plotly_chart(px.scatter(x=y_test, y=pred, labels={'x':'Actual score','y':'Predicted score'}), use_container_width=True)
                    st.caption('Random split may overestimate performance for repeated students or time-dependent records.')
                except Exception as exc:
                    st.error(f'Model could not be trained: {exc}')
with exports:
    st.subheader('Download analysis')
    export_df = working.drop(columns=['_average_score','_passed','_needs_review']).copy()
    export_df['average_score'] = working['_average_score']
    export_df['passed_threshold'] = working['_passed']
    export_df['support_review_flag'] = working['_needs_review']
    st.download_button('Download analyzed CSV', export_df.to_csv(index=False).encode('utf-8-sig'), 'student_analysis.csv', 'text/csv')
    summary = {'generated_at':datetime.now().isoformat(timespec='seconds'),'records':len(working), 'average_score':float(valid_scores.mean()) if len(valid_scores) else None,'pass_rate_percent':float(pass_rate) if np.isfinite(pass_rate) else None,'flagged_for_review':int(working['_needs_review'].sum()),'score_columns':score_cols,'subject_averages':{k:(float(v) if pd.notna(v) else None) for k,v in working[score_cols].mean().items()},'missing_values':{str(k):int(v) for k,v in df.isna().sum().items()}}
    st.download_button('Download JSON summary',json.dumps(summary,indent=2).encode('utf-8'),'student_summary.json','application/json')
    st.caption('Protect student privacy. Exports may contain personally identifiable education records.')
