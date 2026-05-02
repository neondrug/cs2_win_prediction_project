# CS2 Match Outcome Prediction Prototype

This project is an analytical prototype for estimating the probability of a Counter-Strike 2 match outcome using public FACEIT match data.

## Goal
The goal is to demonstrate how data preprocessing, exploratory data analysis, feature engineering, and machine learning can be applied to esports analytics.

## Dataset
The dataset contains aggregated team statistics for CS2/FACEIT matches:
- match winner (`win`)
- map name
- Team A average win percentage
- Team A average K/R ratio
- Team A average ELO
- Team B average win percentage
- Team B average K/R ratio
- Team B average ELO
- Match ID

## Tools
Python, Jupyter Notebook, pandas, NumPy, scikit-learn, matplotlib.

## Models
- Logistic Regression as a baseline model
- Random Forest Classifier as an improved model

## Project outputs
- cleaned and processed dataset
- EDA charts
- model evaluation metrics
- predicted win probabilities
- saved trained model
