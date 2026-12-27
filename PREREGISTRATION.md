# Preregistration: Same steps, different days: household income and the timing of daily steps

Version 1.0. This plan was written before the locked data were opened. The date that counts is the date of the public release that contains this file, as recorded by Zenodo. Later changes appear as new versions, with the reason stated, and never replace this one.

## Metadata

### Description

Two people can walk the same number of steps and have very different days. We test whether US adults with lower household income take fewer of their steps early in the morning than adults with higher income who walk equally much. The data are minute-level step counts from NHANES 2011–2014. The hypotheses come from a random half of the people. The other half has not been analysed and is used for the test.

### Contributors

Juhani Merilehto; Samuli Oja

### License

CC-BY 4.0

### Subject

Kinesiology; Public Health; Applied Statistics

### Tags

physical activity; step count; accelerometer; income; NHANES; flow matching; open data

## Study information

### Research questions

1.  At the same number of steps, is the timing of steps different in adults with lower and higher household income?

2.  Does a generative model of whole days (flow matching) agree with plain regression, and does it make more realistic days than functional principal component analysis (FPCA)?

### Hypotheses

- H1 (directional, primary): the share of steps taken before 9:00 is smaller with lower income.

- H2 (directional, secondary): the average clock time of the steps is later with lower income.

- H3 (method): for both outcomes, the flow matching estimate lies inside the 95% interval of the regression, and a classifier tells its made-up days from real ones less well than FPCA’s, by at least 0.1 in AUC.

## Data description

### Datasets used

Minute-level step counts from the US National Health and Nutrition Examination Survey (NHANES) 2011–2014, PhysioNet version 1.0.2, with the random forest version of the stepcount algorithm, and the NHANES demographic files DEMO_G and DEMO_H.

### Data availability

Publicly available

### Data access

No restrictions. The PhysioNet files are under CC0, and the NHANES files are public-use files. Checksums are in the repository.

### Data identifiers

<https://doi.org/10.13026/d7sw-f662>

### Access date

December 2026

### Data collection procedures

NHANES samples the US population in two-year cycles. Participants wore a wrist accelerometer for up to nine calendar days. The data providers turned the recordings into steps per minute.

### Data collection procedures documentation

<https://physionet.org/content/minute-level-step-count-nhanes/1.0.2/>

### Codebook

<https://wwwn.cdc.gov/nchs/nhanes/>. Fields used: SEQN, RIAGENDR, RIDAGEYR, INDFMPIR, WTMEC2YR, day of the week, minute-level steps and wear status.

## Variables

### Manipulated variables

Not applicable. This is an observational study.

### Measured variables

- **Income group:** family income below 1.30 times the poverty line (lower) or at least 3.50 times (higher). People in between are left out.

- **H1 outcome:** share of the day’s steps taken before 9:00, in %.

- **H2 outcome:** average clock time of the day’s steps, in hours.

- **Further summaries, descriptive only:** share after 18:00, share in the busiest half hour, and number of ten-minute spells with at least 100 steps.

- **Covariates:** steps that day, age, sex, and weekday or weekend.

### Missing data

People without a recorded income ratio are left out. A day is valid with at least 1,368 minutes of wear, at least 420 minutes awake and more than 1,000 steps. Days that fail are left out, and nothing is imputed.

### Unit of analysis

Person-days, with uncertainty calculated by person. A person needs at least three valid days, an age of 18 or over, and an average of 8,000 to 12,000 steps. A fixed hash of the participant number splits people into halves. The exploration half held 581 people with 3,084 days in the two income groups, and the locked half should be about as large.

### Statistical outliers

None are removed beyond the rules for valid days.

### Sampling weights

The main analysis is unweighted, because the question is a comparison at equal steps and not a population estimate. NHANES examination weights are used in a sensitivity check.

## Knowledge of data

### Prior publication or dissemination

None published by us. An exploratory technical report on the first half of the people is drafted. Ghosal et al. (2025, arXiv:2505.05416) reported income differences in daily activity patterns in NHANES 2011–2012, without holding total activity fixed.

### Prior knowledge

Both authors know all results from the exploration half. There, lower income went with 3.3 percentage points fewer steps before 9:00 (95% interval 1.9 to 4.6) and a middle 0.23 hours later (0.05 to 0.41). The other three summaries showed no clear difference.

For the whole dataset, the following was counted before the split: 2,239 adults aged 20 or over with at least three valid days, a known income and an average of 8,000 to 12,000 steps, and their spread over income groups. No timing of steps has been summarised or compared by income in the locked half. The analysis script refuses to build it without the link of this registration.

## Analyses

### Statistical models

**H1 and H2.** Ordinary least squares for each outcome: income group, steps that day, age, age squared, sex and weekend, and squares of these. The estimate is the coefficient of lower income. Its 95% interval is the estimate ± 1.96 standard deviations over 2,000 resamples of people.

**H3.** Flow matching (a convolutional network with 96 channels and ten blocks, 2,500 training steps, seed 0) and FPCA with 95% of the variance both generate a day for every person-day under each income group. Their estimates get intervals from 50 resamples of people. For realism, both learn from one half of the locked people, and a gradient boosting classifier tries to tell their days from those of the other half.

All settings are fixed in src/confirm.py in this repository.

### Effect size

There is no established smallest effect of interest for the timing of steps. We report the size with its interval. For a day of 10,000 steps, 1 percentage point is 100 steps.

### Statistical power

The expected precision comes from the exploration half, which is as large. The half-widths are 1.5 percentage points for H1 and 0.18 hours for H2. With 80% power, we would detect 2.1 points and 0.25 hours. The exploratory H1 difference of 3.3 points is well above this. The exploratory H2 difference of 0.23 hours is slightly below it, so H2 may fail for lack of precision even if it is true.

### Inference criteria

Two-sided 95% intervals. H1 is supported if its interval lies wholly below 0, and H2 if its interval lies wholly above 0. H1 is the only primary test, so no correction for multiple tests is made. If H1 is not supported, the paper says that the exploratory result was not confirmed.

### Assumption violation or model non-convergence

The resampling makes no assumption of normal or independent errors within a person. If flow matching cannot be trained, H3 is reported as not tested. Any other departure from the code is listed in the paper with its reason.

### Reliability and robustness testing

The following are reported whatever they show, and do not change the verdicts. The values are for H1 in the exploration half.

- **Survey weights:** −3.0 points (−4.7 to −1.3)

- **Weekdays only:** −4.2 (−5.8 to −2.5)

- **Weekends only:** −0.9 (−2.8 to 1.1)

- **Ages 25 to 64:** −4.3 (−5.9 to −2.6)

The script has been run on the exploration half, with two refits of the generators instead of 50, and gives the results of the report. In simulations with planted differences, regression recovered the five summaries accurately.

### Exploratory analysis

Differences by age, sex and type of day, and the three further summaries, may be shown. They are labelled exploratory. Income is not randomised, and working hours are not in the model, so no result is described as an effect of income.
