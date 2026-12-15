import numpy as np

from sklearn.metrics import roc_auc_score


def diagnose_draws(targets, probabilities):

    targets = np.asarray(targets, dtype=int)
    probabilities = np.asarray(
        probabilities, dtype=float
    )

    actual_draws = targets == 1

    draw_probabilities = probabilities[:, 1]

    predicted_results = probabilities.argmax(axis=1)

    predicted_draws = predicted_results == 1

    strongest_win = np.maximum(
        probabilities[:, 0],
        probabilities[:, 2],
    )

    draw_gap = strongest_win - draw_probabilities

    return {
        "matches": len(targets),

        "actual_draws": int(actual_draws.sum()),

        "actual_draw_rate": float(
            actual_draws.mean()
        ),

        "predicted_draws": int(
            predicted_draws.sum()
        ),

        "correct_draws": int(
            (predicted_draws & actual_draws).sum()
        ),

        "mean_draw_probability": float(
            draw_probabilities.mean()
        ),

        "mean_probability_actual_draws": float(
            draw_probabilities[actual_draws].mean()
        ),

        "mean_probability_non_draws": float(
            draw_probabilities[~actual_draws].mean()
        ),

        "draw_calibration_bias": float(
            draw_probabilities.mean()
            - actual_draws.mean()
        ),

        "draw_auc": float(
            roc_auc_score(
                actual_draws,
                draw_probabilities,
            )
        ),

        "draw_brier_score": float(
            np.mean(
                (draw_probabilities - actual_draws) ** 2
            )
        ),

        "maximum_draw_probability": float(
            draw_probabilities.max()
        ),

        "mean_gap_actual_draws": float(
            draw_gap[actual_draws].mean()
        ),

        "close_draws_005": int(
            (actual_draws & (draw_gap <= 0.05)).sum()
        ),

        "close_draws_010": int(
            (actual_draws & (draw_gap <= 0.10)).sum()
        ),
    }