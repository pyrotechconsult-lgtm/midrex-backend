# Plant commissioning guide: DRI shaft twin

Version 2.0.0. Extractmet Private Limited.

This guide takes the twin from a demonstration to advice that a control room can use. It covers what to collect, how to calibrate, how to prove value, and when to stop. The software gives advice only. It has no route to equipment, and every set-point stays with the operator.

## 1. The path

| Step | Work | Typical length | Pass when |
|---|---|---|---|
| 1. Scope | Name owners, limits, products and the questions to answer | 1 week | Scope signed by operations and process |
| 2. Data | Collect drawings, 12 to 20 steady periods and a 2-week hourly log | 2 to 4 weeks | Element balances close, section 3 |
| 3. Calibrate | Fit on two thirds of the periods, judge on the rest | 1 week | Held-out errors inside section 4 |
| 4. Replay | Run the 2-week log through the bed | 1 week | Corrected model beats the held laboratory value |
| 5. Shadow | Compare each shift, show nothing to operators | 4 to 6 weeks | Errors hold across ore changes |
| 6. Advisory trial | Operators see advice and record accept or reject | 6 to 8 weeks | Section 7 |
| 7. Review | Keep, change or stop | 1 week | Written decision |

Lengths are planning estimates. They depend mostly on how fast data can be released.

## 2. What to collect

### 2.1 Vessel and lining, once

| Item | Source | Where it goes |
|---|---|---|
| Inner diameter, stockline to bustle, bustle to cooling offtake, cone height, discharge diameter | General arrangement drawing | Shaft design page |
| Lining layers, thickness, last wear survey | Refractory drawing and survey | Shaft design page |
| Shell temperature at 8 or more points per zone | Infrared survey on a calm day | Check of the lining page |

### 2.2 Steady periods

A steady period is an average over at least one residence time, about 5 h, with no input moved by more than the amounts below. Twelve periods are a minimum. Twenty that span the normal range are better. Mark every third one *check* before you look at results.

| Tag | Unit | Steady within | Needed accuracy |
|---|---|---|---|
| Wet ore charge | t/h | 2 % | 1 % on a belt scale checked this month |
| Pellet Fe, moisture, mean size, density | %, %, mm, g/cm³ | one lot | Fe ±0.2 %, moisture ±0.2 % |
| Bustle flow | kNm³/h wet | 2 % | 2 %, corrected to 0 °C and 101.325 kPa |
| Bustle temperature | °C | 8 °C | ±5 °C |
| Bustle H₂, CO, CO₂, CH₄, N₂, H₂O | % wet | 0.5 % | Sum 98.5 to 101.5 % |
| Bustle pressure | bar abs | 0.05 bar | Add the barometer to gauge readings |
| Cooling gas and transition gas flow | kNm³/h | 3 % | 3 % |
| Metallization and carbon | %, wt % | four or more samples | Averages of all samples in the period |
| Top gas temperature, pressure drop, dry top-gas analysis | °C, kPa, % | as measured | State where the thermocouple sits |

### 2.3 Hourly log

Two weeks, one row an hour, same tags. Leave laboratory cells blank between samples. Cut the log at stoppages. Record the time a sample was taken **and** the time its result reached the control room, because the difference is the laboratory delay.

### 2.4 Mistakes that cost the most time

1. Gauge pressure entered as absolute.
2. Flow in a different normal condition, for example 15 °C.
3. Dry gas analysis entered as wet.
4. Metallization from one grab sample instead of the period average.
5. Moisture taken from the stockyard instead of the belt.
6. Laboratory times that are the reporting time, not the sampling time.

## 3. Check the data before fitting

1. Bustle gas must sum to 98.5 to 101.5 % wet. Repair the analyser. Do not rescale.
2. Iron in and out must agree within 2 % over each period.
3. Oxygen lost by the gas must match oxygen removed from ore within 3 %.
4. Hydrogen and carbon must close within 3 % once cooling gas and natural gas are included.
5. Reject any period that fails. Two clean periods teach more than ten doubtful ones.

The reconciliation page shows how a single wrong reading appears and which signal it points to.

## 4. Calibrate

1. Enter the vessel and lining on **Shaft design** and solve once.
2. Open **Site calibration**, load the period file and check the listed columns.
3. Start with the default parameters: reduction rate, hard-to-reduce share, CH₄ cracking, core share, voidage and top-gas offset.
4. Calculate. Read the held-out table first.
5. Look at *Learned from data*. A parameter below 50 % was not identified. Untick it and fit again.
6. Save the record with **Export record**. It holds the data name, factors, errors and version.

| Held-out mean error | Accept | Investigate |
|---|---:|---|
| Metallization | 0.6 % or less | Sampling, ore lots, core share |
| Carbon | 0.12 wt % or less | Cooling-gas analysis, transition gas flow |
| Top gas temperature, after offset | 15 °C or less | Moisture, thermocouple position |
| Pressure drop | 5 kPa or less | Fines, mean size, tap position |

**Before calibration expect an error of 2 to 3 points in metallization.** That is what the model shows on published plants it has not seen.

The top-gas offset absorbs a known model bias. It is not a correction to your thermocouple.

## 5. Replay

1. Open **Log replay**, load the log and enter the real laboratory delay.
2. Keep *Use the calibration* ticked.
3. Compare the corrected model with the *last laboratory value*. If the model does not win on metallization, stop. It would add nothing for the operators.
4. Look at the hours where it is worst. Ore changes and flow steps usually explain them.

## 6. Shadow and advisory use

| Topic | Rule |
|---|---|
| Hosting | A server the plant manages, read-only copy of the data, no path back to the control network |
| Access | Named users through the plant's own sign-on. The shared key in the software is a minimum |
| Refresh | Recalculate every 15 min. Block advice when any required tag is stale or bad |
| Size of moves | Never above the rate limits shown with the advice. One change at a time in the first month |
| Record | Each piece of advice, the operator's decision and the reason |
| Recalibrate | After an ore change, a repair, a new analyser, or when the 7-day mean error passes the limit in section 4 |
| Switch off | Two laboratory results in a row more than 1.5 % from the corrected model |

Work with the site's process-safety team before the trial. IEC 61511 and NIST SP 800-82 Rev. 3 are the usual starting points.

## 7. Prove the value

Measure before you change anything. Use at least four weeks of baseline and the same length of trial, on matched ore.

| Measure | How | Why it is fair |
|---|---|---|
| Standard deviation of metallization | All laboratory results in each phase | Directly shows steadier running |
| Share of product inside specification | Same limits in both phases | What the melt shop feels |
| Natural gas per tonne at equal metallization and carbon | Correct both phases to one quality | Removes the easy saving from lower quality |
| Advice accepted | Decisions log | Shows whether operators trust it |

What one point is worth depends on your prices. In the reference case the set-point search puts one point of metallization at about 66,500 INR per hour at illustrative prices. Enter your own prices before quoting any figure.

The software makes no savings promise. No plant has yet been run with it.

## 8. Who does what

| Role | Hours a week in steps 2 to 6 | Duty |
|---|---:|---|
| Process engineer, owner | 10 | Data, limits, acceptance |
| Laboratory | 3 | Sample times, repeatability |
| Instrumentation | 4 | Analyser, flow and pressure checks |
| Shift operators | 1 each | Decisions log |
| Plant IT | 4 | Hosting, access, backups |
| Extractmet | 20 | Calibration, replay, reports |

## 9. When to stop

Stop and review if held-out errors stay outside section 4 after two rounds of data, if replay does not beat the held laboratory value, or if operators reject more than half of the advice for reasons the model cannot see.
