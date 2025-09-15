import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from cnn_model import ShotCNN
import torch

st.title("NBA Shot Chart App")

# Load example data (replace with your NBA CSV)
try:
    data = pd.read_csv("data/nba_shots.csv")  # columns: player, season, x, y, shot_type, shot_made
except FileNotFoundError:
    st.warning("Data file not found! Please add nba_shots.csv in data/ folder.")
    st.stop()

player_list = data['player'].unique()
selected_player = st.selectbox("Select Player", player_list)

season_list = data['season'].unique()
selected_season = st.selectbox("Select Season", season_list)

shot_type_list = data['shot_type'].unique()
selected_shot_type = st.selectbox("Select Shot Type", shot_type_list)

# Filter data
filtered = data[
    (data['player'] == selected_player) &
    (data['season'] == selected_season) &
    (data['shot_type'] == selected_shot_type)
]

# Plot shot chart
fig, ax = plt.subplots(figsize=(6,5))
ax.scatter(filtered['x'], filtered['y'], c=filtered['shot_made'], cmap='coolwarm', alpha=0.7)
ax.set_title(f"{selected_player} - {selected_season} - {selected_shot_type}")
st.pyplot(fig)

# Placeholder: load CNN model
model = ShotCNN()
st.write("CNN model prediction goes here")

