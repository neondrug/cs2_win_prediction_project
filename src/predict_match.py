import joblib
import pandas as pd

MODEL_PATH = "outputs/models/random_forest_pipeline.joblib"


def predict_match_probability(
    map_name: str,
    team_a_win_percentage: float,
    team_a_kr: float,
    team_a_elo: float,
    team_b_win_percentage: float,
    team_b_kr: float,
    team_b_elo: float,
):
    model = joblib.load(MODEL_PATH)
    row = pd.DataFrame([
        {
            "map": map_name,
            "Team_A_avg_win_percentage": team_a_win_percentage,
            "Team_A_avg_KR": team_a_kr,
            "Team_A_avg_elo": team_a_elo,
            "Team_B_avg_win_percentage": team_b_win_percentage,
            "Team_B_avg_KR": team_b_kr,
            "Team_B_avg_elo": team_b_elo,
        }
    ])

    probabilities = model.predict_proba(row)[0]
    classes = model.classes_
    result = {label: round(float(prob), 4) for label, prob in zip(classes, probabilities)}
    predicted_winner = max(result, key=result.get)
    return predicted_winner, result


if __name__ == "__main__":
    winner, probs = predict_match_probability(
        map_name="de_mirage",
        team_a_win_percentage=58.5,
        team_a_kr=0.78,
        team_a_elo=1900,
        team_b_win_percentage=51.2,
        team_b_kr=0.74,
        team_b_elo=1760,
    )
    print("Predicted winner:", winner)
    print("Probabilities:", probs)
