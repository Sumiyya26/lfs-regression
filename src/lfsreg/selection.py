"""Forward, backward and bidirectional stepwise selection with AIC or BIC."""
import numpy as np
import pandas as pd


def information_criterion(X: pd.DataFrame, y, columns, criterion="bic") -> float:
    """n*ln(SSE/n) + penalty*k for a model with an intercept plus columns.

    The penalty is 2 per coefficient for AIC and ln(n) for BIC. Smaller is
    better. Constants that are the same for every model are left out.
    """
    y = np.asarray(y, float)
    n = len(y)
    design = np.column_stack([np.ones(n)] + [X[c].to_numpy(float) for c in columns])
    beta = np.linalg.lstsq(design, y, rcond=None)[0]
    sse = np.sum((y - design @ beta) ** 2)
    penalty = 2.0 if criterion == "aic" else np.log(n)
    return n * np.log(sse / n) + penalty * design.shape[1]


def stepwise(X: pd.DataFrame, y, direction="forward", criterion="bic") -> dict:
    """Select columns of X by adding and/or dropping one variable at a time.

    direction: "forward" (start empty, only add), "backward" (start full,
    only drop) or "both" (start empty, add or drop, whichever helps most).
    """
    pool = list(X.columns)
    selected = pool.copy() if direction == "backward" else []
    current = information_criterion(X, y, selected, criterion)
    path = [("start", "", current)]

    while True:
        moves = {}
        if direction in ("forward", "both"):
            for c in pool:
                if c not in selected:
                    moves[("add", c)] = information_criterion(X, y, selected + [c], criterion)
        if direction in ("backward", "both"):
            for c in selected:
                moves[("drop", c)] = information_criterion(
                    X, y, [s for s in selected if s != c], criterion)
        if not moves:
            break

        (action, name), score = min(moves.items(), key=lambda kv: kv[1])
        if score >= current - 1e-9:
            break
        selected = selected + [name] if action == "add" else [s for s in selected if s != name]
        current = score
        path.append((action, name, score))

    return {"selected": selected, "score": current, "path": path}