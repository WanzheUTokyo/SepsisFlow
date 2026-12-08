## Hazard ratios of in-hospital death by early course and by onset context.
##
## Early course (landmark at onset + 72 h; time counted from the landmark)
##   M0  cause-specific Cox, unadjusted
##   M1  adjusted for age, sex, SOFA score at onset, vasopressor use, invasive ventilation and onset context
##   M2  M1 + SOFA score at 72 h
##   S1  Fine-Gray subdistribution model with the covariates of M1
##   S2  death from any cause within 28 days of onset, covariates of M1
##   S3  M1 restricted to patients whose first ICU was not the cardiac vascular ICU
## Onset context (time counted from onset)
##   C0  cause-specific Cox, unadjusted
##   C1  adjusted for age, sex, SOFA score at onset, vasopressor use and invasive ventilation
##   C2  C0 in patients outside the cardiac vascular ICU (two contexts)
##   C3  C1 in patients outside the cardiac vascular ICU (two contexts)
##   C4  death from any cause within 28 days, covariates of C1
## Live discharge is a competing event; follow-up is censored at day 28 after onset.
##
## Usage
##   Rscript downstream/prognosis/cause_specific_cox.R <course_frame.csv> <context_frame.csv> <output directory>
##
## Both frames hold one row per patient with
##   T, event      days to the first of death, live discharge and day 28;
##                 0 censored, 1 in-hospital death, 2 live discharge
##   T_ac, ev_ac   days to death from any cause (administrative end otherwise) and its indicator
##   context       onset context; course (course frame only) early course
##   age, male, sofa_T0, vasopressor, invasive_vent, cvicu (first ICU is the cardiac vascular ICU)
##   sofa72        SOFA score at 72 h (course frame only)
##
## Output (aggregate tables)
##   cox_terms.csv                  hazard ratio of every coefficient
##   cox_models.csv                 one row per model: size, events, concordance, proportional-hazards test
##   cox_proportional_hazards.csv   Schoenfeld-residual test of every term
##   cox_time_split.csv             hazard ratios in two periods of follow-up
##   cox_counts.csv                 patients and events per level
##   cox_factor_tests.csv           test of the whole factor (course or context)

suppressPackageStartupMessages({
  library(survival)
  library(data.table)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 3) {
  stop("usage: cause_specific_cox.R <course_frame.csv> <context_frame.csv> <output directory>")
}
OUT <- args[3]
dir.create(OUT, recursive = TRUE, showWarnings = FALSE)

COURSES <- c('De-escalating', 'Early ICU discharge', 'Persistent organ support')
CONTEXTS <- c('Late ICU onset', 'Early onset, non-CVICU', 'Early onset, CVICU')
COVARIATES <- c('age10', 'male', 'sofa_T0', 'vasopressor', 'invasive_vent')
COVARIATE_LABELS <- c(
  age10 = 'Age (per 10 years)',
  male = 'Male sex',
  sofa_T0 = 'SOFA at onset (per point)',
  vasopressor = 'Vasopressor at onset',
  invasive_vent = 'Invasive ventilation at onset',
  sofa72 = 'SOFA at 72 h (per point)'
)

IN_HOSPITAL_DEATH <- 'in-hospital death by day 28 (live discharge competing)'
ANY_CAUSE_DEATH <- 'all-cause death by day 28 after onset'
COURSE_SET <- 'course_72h_landmark'
CONTEXT_SET <- 'context_from_onset'
CONTEXT_SET_NON_CVICU <- 'context_from_onset_first_icu_not_cvicu_two_contexts'


## ------------------------------------------------------------------------------------------ data
prepare <- function(d) {
  d[, death := as.numeric(event == 1)]
  numeric_columns <- c('male', 'vasopressor', 'invasive_vent', 'cvicu', 'death', 'ev_ac', 'event', 'sofa_T0', 'age')
  for (v in intersect(numeric_columns, names(d))) {
    set(d, j = v, value = as.numeric(d[[v]]))
  }
  d[, age10 := age / 10]
  d[, ev3 := factor(event, levels = 0:2, labels = c('censor', 'death', 'discharge'))]
  d
}

course_frame <- prepare(fread(args[1]))
context_frame <- prepare(fread(args[2]))
course_frame[, course := factor(course, levels = COURSES)]
course_frame[, context := factor(context, levels = CONTEXTS)]
context_frame[, context := factor(context, levels = CONTEXTS)]

## Rows without a missing value in the listed columns
complete_rows <- function(d, columns) d[complete.cases(d[, ..columns])]


## ------------------------------------------------------------------------------------------ result tables
terms_out <- list()
models_out <- list()
ph_out <- list()
counts_out <- list()
tests_out <- list()

## Coefficients and summary of one fitted model
record_model <- function(fit, id, set, outcome, model, n, events, ph = TRUE, conc = TRUE) {
  s <- summary(fit)$coefficients
  ci <- exp(confint(fit))
  nm <- rownames(s)
  term <- ifelse(grepl('^course', nm), 'course', ifelse(grepl('^context', nm), 'context', nm))
  level <- sub('^course|^context', '', nm)
  is_covariate <- term %in% names(COVARIATE_LABELS)
  level[is_covariate] <- COVARIATE_LABELS[term[is_covariate]]
  dfm <- length(coef(fit))

  ## proportional hazards (Schoenfeld residuals)
  zp <- if (ph) tryCatch(cox.zph(fit), error = function(e) NULL) else NULL
  gp <- if (!is.null(zp)) zp$table['GLOBAL', 'p'] else NA_real_
  if (!is.null(zp)) {
    tb <- zp$table
    ph_out[[length(ph_out) + 1]] <<- data.table(
      model_id = id, ph_term = rownames(tb), chisq = tb[, 'chisq'], df = tb[, 'df'], p = tb[, 'p'])
  }
  pterm <- function(t) if (!is.null(zp) && t %in% rownames(zp$table)) zp$table[t, 'p'] else NA_real_

  terms_out[[length(terms_out) + 1]] <<- data.table(
    model_id = id, set = set, outcome = outcome, model = model, term = term, level = level,
    hr = exp(s[, 'coef']), ci_lower = ci[, 1], ci_upper = ci[, 2], p_wald = s[, 'Pr(>|z|)'],
    se_log_hr = if ('robust se' %in% colnames(s)) s[, 'robust se'] else s[, 'se(coef)'],
    ph_term_p = sapply(term, pterm))

  cc <- if (conc) tryCatch(unname(fit$concordance['concordance']), error = function(e) NA_real_) else NA_real_
  models_out[[length(models_out) + 1]] <<- data.table(
    model_id = id, set = set, outcome = outcome, model = model, n = n,
    events = events, df = dfm, events_per_variable = events / dfm, ph_global_p = gp, harrell_c = cc,
    loglik_null = fit$loglik[1], loglik_model = fit$loglik[2])
  invisible(fit)
}

## Patients and events per level of the factor
record_counts <- function(d, factor_name, event_name, id) {
  r <- d[, .(n = .N, events = sum(get(event_name))), by = factor_name]
  setnames(r, factor_name, 'level')
  counts_out[[length(counts_out) + 1]] <<- r[, .(model_id = id, level = as.character(level), n, events)]
}

## Test of one factor (course or context): likelihood ratio against the model without the factor
## (Cox models) and Wald test from the fitted coefficients (the only test reported for Fine-Gray).
record_factor_test <- function(fit, id, term, n, events, lr = TRUE) {
  k <- grep(paste0('^', term), names(coef(fit)))
  b <- coef(fit)[k]
  V <- vcov(fit)[k, k, drop = FALSE]
  wald <- as.numeric(t(b) %*% solve(V, b))
  ll_full <- fit$loglik[2]
  ll_red <- NA_real_
  lrs <- NA_real_
  if (lr) {
    red <- if (length(coef(fit)) == length(k)) NULL else update(fit, as.formula(paste('. ~ . -', term)))
    ll_red <- if (is.null(red)) fit$loglik[1] else red$loglik[2]
    lrs <- 2 * (ll_full - ll_red)
  }
  tests_out[[length(tests_out) + 1]] <<- data.table(
    model_id = id, term = term, df = length(k), n = n, events = events,
    loglik_full = ll_full, loglik_reduced = ll_red, lr_chisq = lrs,
    lr_p = if (lr) pchisq(lrs, length(k), lower.tail = FALSE) else NA_real_,
    wald_chisq = wald, wald_p = pchisq(wald, length(k), lower.tail = FALSE),
    robust_variance = !is.null(fit$naive.var))
  invisible(NULL)
}

## Hazard ratios in two periods of follow-up
## (reported when the proportional-hazards test of the adjusted model is rejected)
time_split_hazard_ratios <- function(d, cut, exposure_column, exposure_levels, covariates, id, label, required) {
  sp <- survSplit(Surv(T, death) ~ ., data = as.data.frame(d), cut = cut, episode = 'period')
  sp <- as.data.table(sp)
  for (l in exposure_levels[-1]) {
    for (p in 1:2) {
      sp[, (paste0('x_', make.names(l), '_p', p)) := as.integer(get(exposure_column) == l & period == p)]
    }
  }
  xs <- grep('^x_', names(sp), value = TRUE)
  fml <- as.formula(paste('Surv(tstart, T, death) ~', paste(c(xs, covariates), collapse = ' + ')))
  ft <- coxph(fml, data = sp)
  s <- summary(ft)$coefficients
  ci <- exp(confint(ft))
  k <- grepl('^x_', rownames(s))
  data.table(model_id = id, split = label, required = required, coefficient = rownames(s)[k], hr = exp(s[k, 'coef']),
             ci_lower = ci[k, 1], ci_upper = ci[k, 2], p_wald = s[k, 'Pr(>|z|)'])
}

global_ph_p <- function(id) {
  models_out[[which(sapply(models_out, function(x) x$model_id) == id)]]$ph_global_p
}


## ------------------------------------------------------------------------------------------ early course
## (landmark at onset + 72 h)
M1_COLUMNS <- c('course', COVARIATES, 'context')

## M0: unadjusted
f_m0 <- coxph(Surv(T, death) ~ course, data = course_frame)
record_model(f_m0, 'M0', COURSE_SET, IN_HOSPITAL_DEATH, 'cause-specific Cox, unadjusted',
             nrow(course_frame), sum(course_frame$death))
record_counts(course_frame, 'course', 'death', 'M0')

## M1: adjusted
d1 <- complete_rows(course_frame, c(M1_COLUMNS, 'T', 'death'))
f_m1 <- coxph(Surv(T, death) ~ course + age10 + male + sofa_T0 + vasopressor + invasive_vent + context, data = d1)
record_model(
  f_m1, 'M1', COURSE_SET, IN_HOSPITAL_DEATH,
  paste('cause-specific Cox, adjusted for age, sex, SOFA at onset,',
        'vasopressor and invasive ventilation at onset, onset context'),
  nrow(d1), sum(d1$death))
record_counts(d1, 'course', 'death', 'M1')

## M2: M1 + SOFA at 72 h
d2 <- complete_rows(course_frame, c(M1_COLUMNS, 'sofa72', 'T', 'death'))
f_m2 <- coxph(Surv(T, death) ~ course + age10 + male + sofa_T0 + vasopressor + invasive_vent + context + sofa72,
              data = d2)
record_model(f_m2, 'M2', COURSE_SET, IN_HOSPITAL_DEATH, 'M1 + SOFA at 72 h', nrow(d2), sum(d2$death))
record_counts(d2, 'course', 'death', 'M2')

## S1: Fine-Gray, as finegray() expansion and a weighted Cox model with the patient as cluster
fgin <- as.data.frame(d1[, c('T', 'ev3', M1_COLUMNS), with = FALSE])
fgin$id <- seq_len(nrow(fgin))
fgd <- finegray(Surv(T, ev3) ~ ., data = fgin, etype = 'death')
f_s1 <- coxph(Surv(fgstart, fgstop, fgstatus) ~ course + age10 + male + sofa_T0 + vasopressor + invasive_vent + context,
              weights = fgwt, data = fgd, id = id)
record_model(f_s1, 'S1', COURSE_SET,
             'in-hospital death by day 28, subdistribution hazard (live discharge competing)',
             'Fine-Gray, M1 covariates', nrow(d1), sum(d1$death), ph = FALSE, conc = FALSE)

record_factor_test(f_m0, 'M0', 'course', nrow(course_frame), sum(course_frame$death))
record_factor_test(f_m1, 'M1', 'course', nrow(d1), sum(d1$death))
record_factor_test(f_m1, 'M1', 'context', nrow(d1), sum(d1$death))
record_factor_test(f_m2, 'M2', 'course', nrow(d2), sum(d2$death))
record_factor_test(f_m2, 'M2', 'context', nrow(d2), sum(d2$death))
record_factor_test(f_s1, 'S1', 'course', nrow(d1), sum(d1$death), lr = FALSE)

## S2: death from any cause
d3 <- complete_rows(course_frame, c(M1_COLUMNS, 'T_ac', 'ev_ac'))
f_s2 <- coxph(Surv(T_ac, ev_ac) ~ course + age10 + male + sofa_T0 + vasopressor + invasive_vent + context, data = d3)
record_model(f_s2, 'S2', COURSE_SET, ANY_CAUSE_DEATH, 'Cox, M1 covariates', nrow(d3), sum(d3$ev_ac))
record_counts(d3, 'course', 'ev_ac', 'S2')
record_factor_test(f_s2, 'S2', 'course', nrow(d3), sum(d3$ev_ac))

## S3: first ICU not the cardiac vascular ICU
d4 <- d1[cvicu == 0]
d4[, context := droplevels(context)]
if (any(d4[, .(e = sum(death)), by = course]$e == 0)) {
  stop('S3: a course has no events in patients outside the cardiac vascular ICU')
}
f_s3 <- coxph(Surv(T, death) ~ course + age10 + male + sofa_T0 + vasopressor + invasive_vent + context, data = d4)
record_model(f_s3, 'S3', 'course_72h_landmark_first_icu_not_cvicu', IN_HOSPITAL_DEATH,
             'M1, first ICU not CVICU', nrow(d4), sum(d4$death))
record_counts(d4, 'course', 'death', 'S3')
record_factor_test(f_s3, 'S3', 'course', nrow(d4), sum(d4$death))

course_time_split <- time_split_hazard_ratios(
  d1, 4, 'course', COURSES, c(COVARIATES, 'context'), 'M1',
  'days 3-7 (p1) vs 7-28 (p2) after onset', global_ph_p('M1') < 0.05)


## ------------------------------------------------------------------------------------------ onset context
## (time counted from onset)

## C0: unadjusted
f_c0 <- coxph(Surv(T, death) ~ context, data = context_frame)
record_model(f_c0, 'C0', CONTEXT_SET, IN_HOSPITAL_DEATH, 'cause-specific Cox, unadjusted',
             nrow(context_frame), sum(context_frame$death))
record_counts(context_frame, 'context', 'death', 'C0')

## C1: adjusted
e1 <- complete_rows(context_frame, c('context', COVARIATES, 'T', 'death'))
f_c1 <- coxph(Surv(T, death) ~ context + age10 + male + sofa_T0 + vasopressor + invasive_vent, data = e1)
record_model(
  f_c1, 'C1', CONTEXT_SET, IN_HOSPITAL_DEATH,
  'cause-specific Cox, adjusted for age, sex, SOFA at onset, vasopressor and invasive ventilation at onset',
  nrow(e1), sum(e1$death))
record_counts(e1, 'context', 'death', 'C1')

## C2: unadjusted, first ICU not the cardiac vascular ICU (two contexts)
e2 <- context_frame[cvicu == 0 & context %in% CONTEXTS[1:2]]
e2[, context := droplevels(context)]
f_c2 <- coxph(Surv(T, death) ~ context, data = e2)
record_model(f_c2, 'C2', CONTEXT_SET_NON_CVICU, IN_HOSPITAL_DEATH, 'cause-specific Cox, unadjusted',
             nrow(e2), sum(e2$death))
record_counts(e2, 'context', 'death', 'C2')

## C3: adjusted, first ICU not the cardiac vascular ICU (two contexts)
e3 <- complete_rows(e2, c('context', COVARIATES, 'T', 'death'))
f_c3 <- coxph(Surv(T, death) ~ context + age10 + male + sofa_T0 + vasopressor + invasive_vent, data = e3)
record_model(f_c3, 'C3', CONTEXT_SET_NON_CVICU, IN_HOSPITAL_DEATH, 'cause-specific Cox, C1 covariates',
             nrow(e3), sum(e3$death))
record_counts(e3, 'context', 'death', 'C3')

## C4: death from any cause
e4 <- complete_rows(context_frame, c('context', COVARIATES, 'T_ac', 'ev_ac'))
f_c4 <- coxph(Surv(T_ac, ev_ac) ~ context + age10 + male + sofa_T0 + vasopressor + invasive_vent, data = e4)
record_model(f_c4, 'C4', CONTEXT_SET, ANY_CAUSE_DEATH, 'Cox, C1 covariates', nrow(e4), sum(e4$ev_ac))
record_counts(e4, 'context', 'ev_ac', 'C4')

record_factor_test(f_c0, 'C0', 'context', nrow(context_frame), sum(context_frame$death))
record_factor_test(f_c1, 'C1', 'context', nrow(e1), sum(e1$death))
record_factor_test(f_c2, 'C2', 'context', nrow(e2), sum(e2$death))
record_factor_test(f_c3, 'C3', 'context', nrow(e3), sum(e3$death))
record_factor_test(f_c4, 'C4', 'context', nrow(e4), sum(e4$ev_ac))

context_time_split <- time_split_hazard_ratios(
  e1, 7, 'context', CONTEXTS, COVARIATES, 'C1',
  'days 0-7 (p1) vs 7-28 (p2) after onset', global_ph_p('C1') < 0.05)


## ------------------------------------------------------------------------------------------ output
fwrite(rbindlist(terms_out), file.path(OUT, 'cox_terms.csv'))
fwrite(rbindlist(models_out), file.path(OUT, 'cox_models.csv'))
fwrite(rbindlist(ph_out), file.path(OUT, 'cox_proportional_hazards.csv'))
fwrite(rbind(course_time_split, context_time_split), file.path(OUT, 'cox_time_split.csv'))
fwrite(rbindlist(counts_out), file.path(OUT, 'cox_counts.csv'))
fwrite(rbindlist(tests_out), file.path(OUT, 'cox_factor_tests.csv'))

print(rbindlist(terms_out)[
  term %in% c('course', 'context'),
  .(model_id, level, hr = round(hr, 2), ci_lower = round(ci_lower, 2), ci_upper = round(ci_upper, 2),
    p_wald = signif(p_wald, 2))
])
