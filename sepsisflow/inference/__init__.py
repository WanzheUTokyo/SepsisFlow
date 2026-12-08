"""SepsisFlow inference pipelines.

    inputs             model-ready scoring inputs of a cohort
    feature_frame      recorded feature values  -> model-ready hourly feature frame
    event_tokens       recorded events          -> event tokens and visible-event ranges
    event_embeddings   scoring inputs            -> event representation e(t)
    risk               inputs + e(t)             -> 6/12/24-h risk, calibrated risk, alarms
    patient_state      scoring inputs            -> patient state h(t)
    onset_context      h(T0-)                    -> onset context
    early_course       post-onset trajectory     -> early course
"""
