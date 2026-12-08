## Cumulative incidence of in-hospital death with live discharge as a competing event.
##
## Aalen-Johansen estimates by group and Gray's test between groups. Prognosis by
## onset context is counted from onset; prognosis by early course from the landmark
## at onset + 72 h among patients alive and still in hospital at the landmark.
## The end point is death during the index hospital stay within 28 days of onset,
## with administrative censoring at day 28.
##
## Usage
##   Rscript downstream/prognosis/cumulative_incidence.R <input.csv> <group column> <output.csv> [times ...]
##
## <input.csv> holds one row per patient with
##   time    days from time zero (onset or landmark) to the first of death, live discharge and day 28
##   event   0 censored, 1 in-hospital death, 2 live discharge
##   and the grouping column (for example context or course).
suppressPackageStartupMessages(library(cmprsk))

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 3) stop("usage: cumulative_incidence.R <input.csv> <group column> <output.csv> [times ...]")
input <- args[1]
group <- args[2]
output <- args[3]
times <- if (length(args) > 3) as.numeric(args[-(1:3)]) else c(7, 14, 21, 28)

d <- read.csv(input, check.names = FALSE)
stopifnot(all(c("time", "event", group) %in% names(d)), all(d$event %in% 0:2), all(d$time > 0))
g <- as.character(d[[group]])

fit <- cmprsk::cuminc(ftime = d$time, fstatus = d$event, group = g, cencode = 0)
tp <- cmprsk::timepoints(fit, times)
gray_p <- fit$Tests["1", "pv"]                       # Gray's test for in-hospital death (event code 1)

z <- qnorm(0.975)
rows <- list()
for (level in sort(unique(g))) {
  key <- paste(level, 1)
  est <- tp$est[key, ]
  se <- sqrt(tp$var[key, ])
  ## 95% interval on the log(-log) scale
  low <- est^exp(-z * se / (est * log(est)))
  high <- est^exp(z * se / (est * log(est)))
  rows[[level]] <- data.frame(group = level, time = times, estimate = as.numeric(est), std.error = as.numeric(se),
                              conf.low = as.numeric(low), conf.high = as.numeric(high),
                              n = sum(g == level), deaths = sum(g == level & d$event == 1),
                              discharges = sum(g == level & d$event == 2), gray_p = gray_p)
}
out <- do.call(rbind, rows)
write.csv(out, output, row.names = FALSE)
print(out, row.names = FALSE)
