"""Downstream analyses of SepsisFlow.

    statistics            shared tools: patient bootstrap, discrimination metrics, tests, logistic read-outs
    early_warning         discrimination, calibration, net benefit, alarms and bedside scores
    explanation           TreeSHAP with an ICU-hour-matched reference
    onset_context         agreement with other classifications, prognostic increment of the onset state
    early_course          course anticipation, state trajectories, organ dysfunction
    prognosis             cumulative incidence and Cox models (R)
    external_validation   frozen-parameter evaluation on an external database

The analyses run as modules from the repository root, for example
``python -m downstream.early_warning.evaluate_risk --help``. Each writes aggregate tables only.
"""
