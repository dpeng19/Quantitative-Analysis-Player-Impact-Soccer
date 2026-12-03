# -*- coding: utf-8 -*-
"""
Created on Wed Jul 17 17:16:19 2025

@author: Derek
"""

import pandas as pd
import json
# plotting
import os
import pathlib
import warnings 
import xgboost
from joblib import load
from mplsoccer import Pitch
from itertools import combinations_with_replacement
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
import numpy as np
from mplsoccer import Sbopen
# statistical fitting of models
import statsmodels.api as sm
import statsmodels.formula.api as smf
pd.options.mode.chained_assignment = None
warnings.filterwarnings('ignore')

parser = Sbopen()
competitions = parser.competition()
# Retrieve match data for UEFA EURO 2024 - can change 
# competition_id and season_id for other competitions
competition_id = 55
season_id = 282
matches = parser.match(competition_id, season_id)
match_ids = matches['match_id'].tolist()


# Collect incomplete and completed passes with available StatsBomb 360 freeze-frame data
pass_df = pd.DataFrame()
for count, match in enumerate(match_ids, 1):
    print("Processing match #" + str(match) + " [" + str(count) + "/" + str(len(match_ids)) + " matches processed]")
    events = parser.event(match)[0]
    frame_df = parser.frame(match)[0]
    
    # Filter for passes, excluding throw-ins, and retain passes with freeze-frame data
    passes = events.loc[(events.type_name == 'Pass') & (events.sub_type_name != 'Throw-in')]
    pss_df = passes.loc[(passes.outcome_name == 'Incomplete') | (passes.outcome_name.isnull())]
    pss_df['tracking'] = pss_df.id.apply(lambda x: 1 if len(frame_df.loc[frame_df.id == x]) > 1 else 0)
    pss_df = pss_df[pss_df.tracking == 1]
    
    
    # Initialize spatial features for the five players closest to the pass destination
    # Also initialize distances to the three closest opponents to the passer
    pss_df['player_1_dist'] = 0
    pss_df['player_1_teammate'] = 0
    pss_df['player_2_dist'] = 0
    pss_df['player_2_teammate'] = 0
    pss_df['player_3_dist'] = 0
    pss_df['player_3_teammate'] = 0
    pss_df['player_4_dist'] = 0
    pss_df['player_4_teammate'] = 0
    pss_df['player_5_dist'] = 0
    pss_df['player_5_teammate'] = 0
    pss_df['to_ball_dist_1'] = 100
    pss_df['to_ball_dist_2'] = 100
    pss_df['to_ball_dist_3'] = 100
    
    
    #Convert to appropriate pitch coordinates
    pss_df['x'] = pss_df['x'] * 105/120
    pss_df['y'] = (80 - pss_df['y']) * 68/80
    pss_df['end_x'] = pss_df['end_x'] * 105/120
    pss_df['end_y'] = (80 - pss_df['end_y']) * 68/80
    
    id_list = list(pss_df.id.unique())
    frame_df = frame_df.loc[frame_df.id.isin(id_list)]
    frame_df.id.nunique()
    frame_df['x'] = frame_df['x'] * (105/120)
    frame_df['y'] = (80 - frame_df['y']) * (68/80)
    
    
    # Calculate spatial features for each pass using its freeze-frame data
    for i, row in pss_df.iterrows():
        idx = row['id']
        
        # Retrieve the freeze-frame positions for the current pass
        pass_frame = frame_df.loc[frame_df.id == idx]
        num_players = len(pass_frame)
        distances = []
        is_teammate = []
        dist_df = pd.DataFrame(columns = ['distance', 'is_teammate'])
        
        
        # Calculate distances from the pass destination and identify each player's team
        for j, row2 in pass_frame.iterrows():
            dist_from_ball = np.sqrt((row2.x - row.end_x)**2 + (row2.y - row.end_y)**2)
            if (row2.teammate):
                same_team = 1
            else:
                same_team = 0
            distances.append(dist_from_ball)
            is_teammate.append(same_team)
        dist_df['distance'] = distances
        dist_df['is_teammate'] = is_teammate
        sorted_distances = dist_df.sort_values(by = ['distance'], ascending=True)
        sorted_distances = sorted_distances.reset_index()
    
    
        # Populate spatial features for the five closest players to the pass destination
        if num_players <= 4:
            for k in range(num_players):
                pss_df.at[i, 'player_' + str(k + 1) + '_dist'] = sorted_distances.loc[k].at['distance']
                pss_df.at[i, 'player_' + str(k + 1) + '_teammate'] = sorted_distances.loc[k].at['is_teammate']
            for k in range(num_players, 5):
                pss_df.at[i, 'player_' + str(k + 1) + '_dist'] = 100
                pss_df.at[i, 'player_' + str(k + 1) + '_teammate'] = 1
        else:
            for k in range(5):
                pss_df.at[i, 'player_' + str(k + 1) + '_dist'] = sorted_distances.loc[k].at['distance']
                pss_df.at[i, 'player_' + str(k + 1) + '_teammate'] = sorted_distances.loc[k].at['is_teammate']
                
       
        # Calculate distances to the three closest opponents to capture defensive pressure on the passer        
        pass_frame = pass_frame.loc[pass_frame.teammate == False]
        num_opps = len(pass_frame)
        distances = []
        for j, row2 in pass_frame.iterrows():
            dist_from_ball = np.sqrt((row2.x - row.x)**2 + (row2.y - row.y)**2)
            distances.append(dist_from_ball)
        distances.sort()
    
    
    
        if num_opps <= 2:
            for k in range(num_opps):
                pss_df.at[i, 'to_ball_dist_' + str(k + 1)] = distances[k]
        else:
            for k in range(3):
                pss_df.at[i, 'to_ball_dist_' + str(k + 1)] = distances[k]
        
    # Combine pass data from each match
    pass_df = pd.concat([pass_df, pss_df])

pass_df = pass_df.reset_index(drop = True)
# Create labels indicating whether each pass was completed or incomplete
pass_df['acc_pass'] = pass_df.apply(lambda x: 1 if pd.isnull(x.outcome_name) else 0, axis=1).astype(object)



# Prepare traditional pass features from event data
pass_df['height'] = pass_df.pass_height_name.apply(lambda x: 0 if x == 'Ground Pass' else (1 if x == 'Low Pass' else 2))
pass_df['under_pressure'] = pass_df.under_pressure.apply(lambda x: 1 if x == 1 else 0)
pass_df['pass_cross'] = pass_df.pass_cross.apply(lambda x: 1 if x == True else 0)
pass_df['cut_back'] = pass_df.pass_cut_back.apply(lambda x: 1 if x == True else 0)
pass_df['no_touch'] = pass_df.pass_no_touch.apply(lambda x: 1 if x == True else 0)
pass_df['body_part_id'] = pass_df.body_part_id.fillna(0)
#pass_df['body_part_id'].unique()
pass_df['technique_id'] = pass_df.technique_id.fillna(0)
#pass_df['technique_id'].unique()
pass_df['is_header'] = pass_df.body_part_name.apply(lambda x: 1 if x == 'Head' else 0)
pass_df['is_through'] = pass_df.technique_name.apply(lambda x: 1 if x == 'Through Ball' else 0)
#pass_df.is_through.value_counts()

#save the pass dataset with engineered features
pass_df.to_json('passes_euro_2024.json', orient = 'split', compression = 'infer', index=True)



# Select features for the pass completion model
cols = pass_df.columns
var = ['x', 'end_x', 'height', 'under_pressure', 'pass_cross', 'pass_length', 'body_part_id', 'technique_id', 'is_through', 'is_header',  'no_touch']
for i in range(1, 6):
    var.append('player_' + str(i) + '_dist')
    var.append('player_' + str(i) + '_teammate')

for i in range(1, 4):
    var.append('to_ball_dist_' + str(i))





X = pass_df[var].values
y = pass_df['acc_pass'].values
y=y.astype('int')

# Split the data into training and testing sets and scale features
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, log_loss
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
import xgboost
import joblib
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=15, stratify=y)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train and evaluate the XGBoost pass completion model
model = xgboost.XGBClassifier(n_estimators = 100, max_depth = 4, colsample_bytree= 0.6, eta = 0.1, subsample=0.8, random_state=123)

model.fit(X_train, y_train)
y_pred = model.predict(X_test)
pass_prob = model.predict_proba(X_test)[::,1]
print("Test Accuracy:", accuracy_score(y_test, y_pred))
print("Test ROC AUC:", roc_auc_score(y_test, pass_prob))
print("Test Log Loss:", log_loss(y_test, pass_prob))

print("Train Accuracy:", accuracy_score(y_train, model.predict(X_train)))
print("Train ROC AUC:", roc_auc_score(y_train, model.predict_proba(X_train)[:, 1]))
print("Train Log Loss:", log_loss(y_train, model.predict_proba(X_train)[:, 1]))


joblib.dump(model, 'best_pass_model.pkl')

#load saved model
#model = joblib.load('best_pass_model.pkl')



'''roc curves graphed'''
from sklearn.metrics import roc_curve, roc_auc_score, brier_score_loss


#Plot ROC curve
fpr, tpr, _ = roc_curve(y_test,  pass_prob)
auc = roc_auc_score(y_test, pass_prob)
plt.plot(fpr,tpr,label= "AUC = " + str(auc)[:4])
plt.plot([0, 1], [0, 1], color='black', ls = '--')
plt.legend()
plt.ylabel('True Positive Rate')
plt.xlabel('False Positive Rate')
plt.title('ROC curve: XGBoost Pass Prob Model')


#example test on pass
'''
pss_ex = pass_df.loc[391]
X = pss_ex[var].values.reshape(1, -1)
model.predict_proba(X)[::,1]
'''



