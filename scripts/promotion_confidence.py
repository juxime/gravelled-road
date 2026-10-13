"""Exact one-sided binomial bounds for independently seeded confirmation games."""
import math


def binomial_lower(wins, games, alpha):
    """Clopper-Pearson lower bound; draws count as non-wins."""
    if not 0 <= wins <= games or games < 1 or not 0 < alpha < 1:
        raise ValueError("Invalid binomial confidence inputs")
    if wins == 0:
        return 0.0
    if wins == games:
        return alpha ** (1 / games)
    log_choose = math.lgamma(games + 1) - math.lgamma(wins + 1) - math.lgamma(games - wins + 1)
    low, high = 0.0, wins / games
    for _ in range(60):
        probability = (low + high) / 2
        term = math.exp(log_choose + wins * math.log(probability)
                        + (games - wins) * math.log1p(-probability))
        tail = term
        ratio = probability / (1 - probability)
        for k in range(wins, games):
            term *= (games - k) / (k + 1) * ratio
            tail += term
            if term < tail * 1e-15:
                break
        if tail < alpha:
            low = probability
        else:
            high = probability
    return low


def confirmation_confidence(report, threshold, alpha=0.05):
    """Simultaneous bounds over every opponent and both balanced colors.

    Each color has its own win probability. Bonferroni bounds on both colors
    imply a bound on their equal-weight average without assuming equal color
    strength. The confidence statement applies to this fresh confirmation.
    """
    opponents = report["opponents"]
    per_color_alpha = alpha / (2 * len(opponents))
    rows = []
    for opponent in opponents:
        colors = [opponent["white"], opponent["black"]]
        counts = [sum(color) for color in colors]
        if counts[0] != counts[1] or not counts[0]:
            raise ValueError("Confidence gate requires balanced, nonempty colors")
        if [sum(color[i] for color in colors) for i in range(3)] != [
                opponent["wins"], opponent["draws"], opponent["losses"]]:
            raise ValueError("Color outcomes disagree with total outcomes")
        bounds = [binomial_lower(color[0], count, per_color_alpha)
                  for color, count in zip(colors, counts)]
        rows.append({"paragon_id": opponent["paragon_id"],
                     "win_rate": opponent["wins"] / sum(counts),
                     "white_lower_bound": bounds[0], "black_lower_bound": bounds[1],
                     "lower_bound": sum(bounds) / 2})
    minimum = min(row["lower_bound"] for row in rows)
    return {"method": "one-sided Clopper-Pearson, Bonferroni over opponents and colors",
            "confidence_level": 1 - alpha, "per_color_alpha": per_color_alpha,
            "draws_count_as_wins": False, "minimum_lower_bound": minimum,
            "passed": minimum >= threshold, "opponents": rows}
