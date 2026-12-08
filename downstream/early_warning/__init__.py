"""Early-warning evaluation of hourly risk predictions.

    cohort            scoring frame of a cohort with its patient bootstrap
    discrimination    AUROC, AUPRC and Brier score with paired differences
    alarms            alarm replay: first alarm of each stay, burden and lead time
    burden_matching   detection at the alarm burden of the bedside scores
    calibration       observed-to-expected ratio, calibration slope and intercepts
    decision_curve    net benefit over threshold probabilities
    bedside_scores    qSOFA, SIRS and NEWS2 at every scoring hour
    evaluate_risk     command-line entry point
"""
