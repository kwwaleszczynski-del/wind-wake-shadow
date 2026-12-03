# Kelmarsh wind farm: shadow flicker and wakes

[![tests](https://github.com/kwwaleszczynski-del/wind-wake-shadow/actions/workflows/ci.yml/badge.svg)](https://github.com/kwwaleszczynski-del/wind-wake-shadow/actions/workflows/ci.yml)

Shadow flicker maps, wake flow maps and wake losses for the six-turbine Kelmarsh wind farm (Senvion MM92, UK),
built on the open SCADA dataset published by Cubico. Shadow flicker is mapped on a regular grid with an analytic
sun-path model, as an astronomical worst case and as an expected case using measured sunshine, rotor operation
and rotor orientation. Three engineering wake models are run on the real layout with PyWake for flow maps and
the annual wake loss, and checked against six years of 10-minute SCADA.

**Interactive version:** [kwwaleszczynski-del.github.io/wind-wake-shadow](https://kwwaleszczynski-del.github.io/wind-wake-shadow/)
(switchable flicker maps, animated flow map, turbine-by-turbine model comparison).

![worst-case and expected flicker hours](docs/img/shadow_maps.png)

## Results at a glance

- **Shadow flicker, out to the LAI 20 % reach** (1.5 km: where a blade of the assumed 2.2 m mean depth still
  covers a fifth of the sun): the astronomical worst case exceeds 30 h/year on **2.9 km²** around the farm, up to
  1.0 km from the nearest turbine. The reach decides this only when it is shorter than about 1 km: the 10 rotor
  diameter limit of UK guidance (920 m) cuts it to 2.4 km² and 860 m, while 15 D, 20 D and the LAI reach for
  1.8-2.6 m blade depth all give 2.7-2.9 km². Sunshine (23-43 % of daylight hours, Met Office Oxford), rotor
  operation (~90 % of daylight time) and rotor orientation bring the expected hours down to **20 % of the worst
  case**; 2.4 km² still sees more than 8 h/year in that expected case.
- **Annual wake loss** over the measured wind climate: 7.7 % with the Niayifar & Porte-Agel Gaussian model,
  9.0 % with Jensen (k = 0.075) and 10.0 % with TurbOPark (gross AEP 34.9 GWh from nacelle wind speeds), at the
  12.7 % ambient turbulence intensity the nacelle anemometers measure. That TI is probably too high (the
  anemometers sit behind the rotor); at 8-10 % the Gaussian loss is 8.5-9.2 %, Jensen and TurbOPark stay put.
- **Against SCADA** (159,289 ten-minute records with all six turbines in partial load, 2016-2021) the measured
  wake loss in the sample is **9.2 %** (9.0-9.5 % when whole days are resampled). The Gaussian model gives 9.7 %
  (0.3-0.6 points above), Jensen 11.4 %, TurbOPark 12.1 %. The Gaussian model also fits the waked directions best
  (RMSE 0.106 against 0.117 and 0.133), in every bootstrap replicate and at every TI tried; how close its sample
  loss comes depends on the TI, though: at 8 % it gives 11.3 %, as much as Jensen. The sector-by-sector comparison
  on the same records, with a GPU large-eddy simulation next to the three models, is in
  [wind-les-gpu](https://github.com/kwwaleszczynski-del/wind-les-gpu).
- **Measured wakes are deeper than the Gaussian and mostly than the Jensen model.** Relative to each turbine's
  own level just beside the wake, the measured minimum is deeper than the Gaussian model's in all 15 pairs where
  that level can be measured (2.9-5.3 rotor diameters) and deeper than Jensen's in 12 of them. TurbOPark matches
  the closest single wakes (0.28-0.31 of free stream at 2.9-3.3 D, measured 0.26-0.31) and is too deep everywhere
  else (0.18-0.36 against 0.33-0.65 measured). The T3-T5-T6 row and the east-north-easterly pairs, where wakes
  look shallow, are discussed in section 4.
- **The SCADA wind direction is well calibrated**: shifting the measured curves by -8 to +8 deg, the best match to
  the model is at +2 deg, one direction bin.

## 1. Shadow flicker

Hours of flicker per year on a 10 m grid (4.6 x 4.6 km), with no buildings, terrain or screening: the maps above
show where flicker is geometrically possible, not who would see it.

**Reach.** Treated as a disc, a rotor would cast flicker kilometres away, where a single blade is far too thin to
dim the sun. The maps stop where the German LAI guidance stops: at the distance where a blade still covers 20 % of
the solar disc, the blade taken as a rectangle of mean depth = (maximum depth + depth at 0.9 x rotor radius) / 2.
That distance is about 681 x the mean blade depth. MM92 blade drawings are not public; 45 m blades of this class
have a maximum chord of about 3.0-3.6 m and 1.0-1.3 m at 0.9 R, so the maps use 2.2 m (reach 1,499 m).

| LAI 20 % reach, 2.2 m mean blade depth | value |
|---|---:|
| worst case, maximum on the grid (next to a tower) | 1,078 h/year, 389 min/day |
| area above 30 h/year (worst case) | 2.86 km² |
| area above 30 min on the worst day | 3.11 km² |
| furthest point above 30 h/year from the nearest turbine | 999 m |
| expected case / worst case, summed over the grid | 0.20 |
| area above 8 h/year (expected case) | 2.37 km² |

How much the reach matters ([`results/shadow_reach_sensitivity.csv`](results/shadow_reach_sensitivity.csv), all
from the same sun positions):

| reach limit | reach | > 30 h/year (worst case) | furthest > 30 h/year | > 30 min on the worst day | > 8 h/year (expected) |
|---|---:|---:|---:|---:|---:|
| 10 D (UK guidance) | 920 m | 2.38 km² | 857 m | 2.64 km² | 2.04 km² |
| LAI 20 %, blade depth 1.8 m | 1,226 m | 2.71 km² | 939 m | 2.89 km² | 2.29 km² |
| 15 D | 1,380 m | 2.82 km² | 987 m | 3.06 km² | 2.35 km² |
| **LAI 20 %, blade depth 2.2 m (maps)** | **1,499 m** | **2.86 km²** | **999 m** | **3.11 km²** | **2.37 km²** |
| LAI 20 %, blade depth 2.6 m | 1,771 m | 2.89 km² | 1,008 m | 3.19 km² | 2.39 km² |
| 20 D | 1,840 m | 2.89 km² | 1,016 m | 3.19 km² | 2.39 km² |

The zone above 30 h/year ends about 1 km from the nearest turbine, so any reach beyond about 1.2 km changes it by
less than 0.2 km²; the 10 D limit stops inside it and drops 0.5 km². The area with any flicker at all is set by the
reach itself (3.7 km² at 10 D, 7.3 km² at 1.5 km, 9.8 km² at 20 D) and means nothing without it.

The 30 h/year, 30 min/day (worst case) and 8 h/year (expected case) values are the reference values of the
German LAI guidance, the most widely used numeric limits, here applied with LAI's own reach criterion; they are
shown as reference lines only, not as a compliance assessment (values and their applicability to be verified for
any real site).

![flicker calendar at one grid point](docs/img/shadow_calendar.png)

The calendar shows when flicker happens at one arbitrary grid point 1 km east of the farm: evening shadows from
24 March to 20 September, 78 h/year in the worst case, 44 h of them from T6, the nearest turbine; all six
turbines are within the 1.5 km reach.

## 2. Wake flow maps

![Gaussian wake model turning through all wind directions](docs/img/flow_animation.gif)

![flow maps for four wind directions](docs/img/flow_maps.png)

Hub-height wind speed relative to the free stream at 8 m/s in the Gaussian model. The farm is a loose cluster,
so most directions line up at least one pair: north-west and south-east winds along T2-T1 (2.9 D) and the
T3-T5-T6 row, south-west winds (the prevailing ones) along T2-T3, T1-T5 and T4-T6.

![the three models for the same direction](docs/img/model_maps.png)

The three models differ most in the far wake: Jensen's top-hat wake expands linearly and keeps a sharp edge,
the Gaussian wake recovers quickest at this site's turbulence (12.7 %), TurbOPark keeps a narrow, deep wake for
kilometres.

## 3. Wind climate, AEP and where the losses come from

![energy rose and wake loss per sector](docs/img/wake_loss_rose.png)

The wind climate comes from SCADA: for each 10-minute record, the mean nacelle wind speed of the turbines that
are in free stream for that direction (IEC 61400-12-1 disturbed sectors), scaled to 78.5 m; Weibull fits in 12
sectors. 44 % of the gross energy comes from 195-255 deg. Frequencies and Weibull parameters are per 30-deg sector;
PyWake runs every 1 deg with its sector's values and the losses below are summed per 10 deg, so the energy share
is flat within each 30-deg sector and only the wake loss resolves the 10-deg steps.

| model | gross AEP (GWh) | net AEP (GWh) | wake loss |
|---|---:|---:|---:|
| Jensen (k = 0.075) | 34.92 | 31.78 | 9.0 % |
| Niayifar & Porte-Agel Gaussian | 34.92 | 32.23 | 7.7 % |
| TurbOPark | 34.92 | 31.44 | 10.0 % |

Per turbine (Gaussian model) the losses range from 3.3 % for T2 (upwind in the prevailing directions) to 11.5 %
for T5 in the middle of the farm. The worst 10-deg sectors lose 20-26 % (120-130 deg and 300-310 deg, along
the T3-T5-T6 row) but carry little energy; the prevailing 240-250 deg sectors lose 10-11 %. Per-turbine and
per-sector tables: [`results/aep_by_turbine.csv`](results/aep_by_turbine.csv),
[`results/wake_loss_by_sector.csv`](results/wake_loss_by_sector.csv).

## 4. Models against SCADA

The comparison asks one question per turbine and direction: how much power does the turbine produce relative to
the turbines that are in free stream at the same time?

![single and multiple wakes, measured vs modelled](docs/img/pair_profiles.png)

![all six turbines](docs/img/validation_turbines.png)

Sample wake loss and error in the waked direction bins, with 5-95 % ranges from 200 bootstrap replicates that
resample whole days (records within a day are correlated; the same days for SCADA and models, site factors
refitted each time; [`results/validation_bootstrap.csv`](results/validation_bootstrap.csv)):

| | wake loss in the sample | 5-95 % | RMSE in waked bins | 5-95 % |
|---|---:|---:|---:|---:|
| SCADA (measured) | 9.2 % | 9.0-9.5 % | | |
| Jensen (k = 0.075) | 11.4 % | 11.2-11.7 % | 0.117 | 0.1151-0.1201 |
| Niayifar & Porte-Agel Gaussian | 9.7 % | 9.5-9.9 % | 0.106 | 0.1046-0.1095 |
| TurbOPark | 12.1 % | 11.9-12.4 % | 0.133 | 0.1305-0.1354 |

Paired, the models overestimate the sample loss by 0.3-0.6 points (Gaussian), 2.1-2.3 (Jensen) and 2.8-3.0
(TurbOPark); the Gaussian model has the lowest RMSE in all 200 replicates. Resampling covers sampling noise
only. The ambient turbulence intensity, which the Gaussian model and TurbOPark use and the nacelle anemometers
behind the rotor probably overstate, moves the numbers more ([`results/ti_sensitivity.csv`](results/ti_sensitivity.csv)):

| ambient TI | annual wake loss: Jensen / Gaussian / TurbOPark | sample wake loss | RMSE in waked bins |
|---|---|---|---|
| 8.0 % | 9.0 % / 9.2 % / 10.1 % | 11.4 % / 11.3 % / 12.2 % | 0.117 / 0.110 / 0.135 |
| 10.0 % | 9.0 % / 8.5 % / 10.0 % | 11.4 % / 10.5 % / 12.2 % | 0.117 / 0.103 / 0.134 |
| 12.7 % (measured) | 9.0 % / 7.7 % / 10.0 % | 11.4 % / 9.7 % / 12.1 % | 0.117 / 0.106 / 0.133 |

Jensen's wake expansion is fixed (k = 0.075), so TI does not enter it; TurbOPark moves by 0.1 point. The Gaussian
model keeps the lowest RMSE at every TI (best at 10 %), but its close match to the measured sample loss holds only
at the measured 12.7 %: at 8 % it predicts as much loss as Jensen. The annual Gaussian loss spans 7.7-9.2 % over
this range. [wind-les-gpu](https://github.com/kwwaleszczynski-del/wind-les-gpu) evaluates the same records through
the same code path, sector by sector and with a large-eddy simulation added.

Deepest normalised power of the downstream turbine within +-15 deg of full alignment, for all 18 pairs closer than
6 rotor diameters ([`results/pair_deficits.csv`](results/pair_deficits.csv)). "Beside the wake" is the downstream
turbine's median normalised power 15-45 deg either side of the alignment, where it is outside every wake: the
site factor is one number per turbine, this is its level in these particular directions (blank where no
wake-free bins exist there).

| downstream behind upstream | spacing | wind from | SCADA | SCADA beside the wake | Jensen | Gaussian | TurbOPark |
|---|---:|---:|---:|---:|---:|---:|---:|
| T2 behind T1 | 2.9 D | 143 deg | 0.31 | 1.07 | 0.36 | 0.38 | 0.28 |
| T1 behind T2 | 2.9 D | 323 deg | 0.26 | 0.94 | 0.38 | 0.39 | 0.29 |
| T5 behind T3 | 3.3 D | 304 deg | 0.30 | 0.99 | 0.41 | 0.45 | 0.31 |
| T3 behind T5 | 3.3 D | 124 deg | 0.33 | 0.99 | 0.32 | 0.39 | 0.18 |
| T6 behind T5 | 3.8 D | 301 deg | 0.46 | 1.12 | 0.37 | 0.44 | 0.19 |
| T5 behind T6 | 3.8 D | 121 deg | 0.39 | 0.97 | 0.45 | 0.49 | 0.32 |
| T3 behind T2 | 4.2 D | 248 deg | 0.38 | 0.99 | 0.48 | 0.52 | 0.34 |
| T2 behind T3 | 4.2 D | 68 deg | 0.54 | 1.09 | 0.49 | 0.53 | 0.33 |
| T5 behind T4 | 4.3 D | 186 deg | 0.41 | 0.99 | 0.49 | 0.52 | 0.33 |
| T4 behind T5 | 4.3 D | 6 deg | 0.42 | | 0.49 | 0.52 | 0.32 |
| T6 behind T4 | 4.4 D | 238 deg | 0.49 | 1.08 | 0.50 | 0.53 | 0.35 |
| T4 behind T6 | 4.4 D | 58 deg | 0.51 | 1.03 | 0.51 | 0.55 | 0.34 |
| T3 behind T1 | 4.5 D | 209 deg | 0.48 | | 0.50 | 0.54 | 0.35 |
| T1 behind T3 | 4.5 D | 29 deg | 0.43 | 0.99 | 0.51 | 0.55 | 0.34 |
| T4 behind T1 | 4.9 D | 297 deg | 0.42 | 1.03 | 0.49 | 0.51 | 0.34 |
| T1 behind T4 | 4.9 D | 117 deg | 0.50 | 1.04 | 0.53 | 0.56 | 0.34 |
| T5 behind T1 | 5.3 D | 247 deg | 0.49 | 1.00 | 0.57 | 0.61 | 0.36 |
| T1 behind T5 | 5.3 D | 67 deg | 0.65 | | 0.56 | 0.59 | 0.35 |

What the comparison shows:

- **The wakes depend on direction, and so does the reference.** In raw numbers 15 of the 18 measured wakes are
  deeper than the Gaussian model's; the three exceptions are T6 behind T5 (301 deg) and the east-north-easterly
  T2 behind T3 (68 deg) and T1 behind T5 (67 deg). For the first two the downstream turbine runs 12 % and 9 %
  above its average level just beside the wake; relative to that level both wakes are deeper than modelled (0.42
  against 0.44, 0.50 against 0.53), as are all 15 wakes where the level can be measured. T1 behind T5 has no
  wake-free bins nearby and stays shallower than every model. The east-north-easterly sector also has the highest
  ambient turbulence intensity on the nacelle anemometers (14.9 % at 45-75 deg against 11.2-11.3 % at 285-345 deg,
  [`results/wind_climate.csv`](results/wind_climate.csv)), which speeds up wake recovery; the models get one TI for
  every direction.
- **In the row T3-T5-T6 the depth follows the pair, not the position in the row**, so the extra turbulence of a
  first wake does not explain it. Wind from the north-west: T5, first in the wake, drops to 0.30 and T6, second,
  to 0.46. From the south-east the order reverses, and the second turbine is now the deeper one: T5 (first, behind
  T6) 0.39, T3 (second, behind T5 and T6) 0.33. Relative to the level beside the wake, the T3-T5 pair sits at
  0.30-0.34 in both directions and the T5-T6 pair at 0.40-0.42. The T5-T6 pair is wider (3.8 D against 3.3 D) and
  offset in height: T6's hub is at 203.5 m above sea level against 221.4 m for T5 and 222.0 m for T3, 18 m or
  0.2 D lower, from 8 m lower ground and a 10 m shorter tower. Re-running the models with every hub at its altitude
  instead of its height above the ground moves the four row minima by at most 0.03 and lowers each model's RMSE
  slightly (Gaussian 0.106 to 0.105; [`results/hub_level_check.csv`](results/hub_level_check.csv)), so the offset
  alone does not account for it either. T6 is also the turbine with the least certain normalisation: site factor
  0.82, and 1.12 just beside the wake from the north-west.
- Averaging the model over a Gaussian spread of wind direction (sigma 2.5-7.5 deg, often used to mimic 10-minute
  averaging) makes the fit worse for Jensen and Gaussian ([`results/validation_summary.csv`](results/validation_summary.csv)):
  the measured wakes are already narrow, so the farm-mean direction from six nacelle vanes is a good
  reference.
- Outside the wakes the measured curves wander between 0.82 and 1.15. Those are direction-dependent terrain and
  roughness effects (ground elevation varies by 22 m across the site) that one site factor per turbine cannot
  remove; the "beside the wake" column shows them for the waked directions. They add the same error to every
  model.

![farm efficiency by direction](docs/img/farm_efficiency.png)

## Method

**Wake model choice: PyWake (DTU).** PyWake runs the same simulation object for AEP with and without wakes over a
Weibull wind rose (one call each), for time series of measured inflow and for flow maps; it handles the two hub
heights as turbine types and ships literature implementations of the three model families compared here. It is
a pip-installable pure-Python package, which keeps CI simple. FLORIS (NREL) would work as well; it is built
around wind farm control (yaw and wake steering), which this project does not need.

**Turbine.** Senvion MM92 catalogue power curve (Open Energy Platform turbine library, 1.225 kg/m³). No Ct
curve is public, so Ct comes from PyWake's generic turbine model for the same rotor and rating (Ct 0.8 in
partial load, momentum theory above rated); its own power curve stays within 70 kW of the catalogue curve. T3
and T6 have 68.5 m hubs, the others 78.5 m; power-law shear 0.2.

**Models.** Jensen (1983) with k = 0.075 and squared-sum superposition; Niayifar & Porte-Agel (2016) Gaussian
wake with Crespo-Hernandez added turbulence and linear superposition; TurbOPark (Nygaard et al. 2022) as
implemented in PyWake (squared-sum superposition, ground mirror). Ambient
turbulence intensity 12.7 %: the median nacelle-anemometer TI of free-stream turbines at 7.5-8.5 m/s (11.2-14.9 %
by 30-deg sector); 8 % and 10 % are run as a sensitivity, since an anemometer behind the rotor adds rotor
turbulence. A second run puts every hub at its altitude (ground elevation + hub height, relative to the mean
ground) instead of its height above flat ground, the other bound for how far a wake follows the terrain.

**SCADA comparison.** Records where all six turbines produce more than 20 kW with blade pitch below 5 deg
(no stops, derating or curtailment) and a wind direction. Farm direction: circular mean of the six nacelle
direction signals (nacelle position + vane; they agree to within a few degrees). Free-stream turbines per
direction from the IEC 61400-12-1 Annex A disturbed sectors. Each turbine's power is divided by a site factor (its
power relative to the other free turbines when it is itself free, iterated to a fixed point); the reference wind
speed is the free-stream power inverted on the catalogue curve, kept between 5 and 10 m/s. Every record is run
through each model at its own wind speed and direction and processed exactly like the measurements. Bins are
2 deg wide; the 95 % interval of a bin uses the number of distinct days as the sample size. Sample losses and
RMSEs get a day-block bootstrap: 200 replicates drawing whole days with replacement, the same draw for SCADA and
every model (so differences are paired), site factors refitted in each.

**Shadow flicker.** During one day the sun moves on a circle of almost constant declination at 15 deg of hour
angle per hour. Seen from a receptor, a rotor facing the sun covers a cap of angular radius atan(R/d) around the
hub, so the time the sun spends behind it has a closed form; one (receptor, turbine, day) costs a few array
operations instead of 1,440 sun positions, and the tests check it against 1-minute time stepping (agreement
within 1 %). Overlapping shadows of two turbines count once. Assumptions: flat terrain, receptors 2 m above
ground, sun at least 3 deg above the horizon, shadow out to the LAI 20 % reach of a 2.2 m mean blade depth
(1,499 m horizontal distance; for 20 % cover a blade spans 0.315 solar radii, so reach = depth / (0.315 x
tan 0.267 deg)), with 10 D, 15 D, 20 D and 1.8 / 2.6 m depths from the same sun positions. Expected case =
worst-case minutes per turbine and month x monthly sunshine fraction (Met Office Oxford, 1991-2020 normal) x
share of daylight time the rotor turned x mean |cos| of the angle between the rotor axis and the
receptor-turbine line, both from SCADA 2016-2021.

## Limitations

- **Nacelle anemometry.** The wind climate and TI come from anemometers behind the rotor (no met mast), so the
  absolute AEP is indicative; wake losses in percent are much less sensitive, except to the TI in the Gaussian
  model (7.7-9.2 % annual loss for TI 12.7-8 %).
- **Measured loss is a sample loss.** The 9.2 % holds for partial-load records with every turbine running; it
  is not the annual wake loss, and the comparison does not test the models above rated wind speed. The bootstrap
  ranges cover sampling noise only, not the choice of TI, site factors or record filters.
- **One TI and one site factor per turbine for all directions.** Both vary with direction at this site (TI
  11.2-14.9 % by sector, a turbine's level beside a wake 0.94-1.12); the pair table shows where that matters.
- **Blade depth assumed.** The flicker reach uses a 2.2 m mean blade depth from public data on 45 m blades, not
  MM92 drawings; over 1.8-2.6 m the area above 30 h/year moves by -0.15 / +0.03 km².
- **No thrust curve from the manufacturer**, a generic one; shear exponent assumed, not measured.
- **Terrain.** Neither the wake models nor the flicker model include terrain; the site is gently rolling (ground
  elevation 135-157 m at the turbines).
- **Expected flicker** treats sunshine, operation and wind direction as independent and uses monthly averages;
  sunshine comes from a station 75 km away. The yaw factor scales the shadow duration with the rotor's
  projected width, an approximation for low sun.

## Reproduce

```bash
python -m venv .venv
.venv/Scripts/pip install -e ".[dev]"        # Linux/macOS: .venv/bin/pip
ruff check . && pytest -q                      # 59 tests, offline, ~20 s
python -m wind_wake_shadow fetch               # Kelmarsh SCADA 2016-2021 from Zenodo (~1.7 GB) + Met Office file
python -m wind_wake_shadow run                 # ~8 min: results/, docs/img/, docs/index.html
```

Already have the Kelmarsh data from the companion
[wind-power-curve-kelmarsh](https://github.com/kwwaleszczynski-del/wind-power-curve-kelmarsh) project? Point
`--data-dir` (or `KELMARSH_DATA_DIR`) at its `data` folder; its Parquet cache is reused and only the small
Met Office file is downloaded (`fetch --sunshine-only`).

```
src/wind_wake_shadow/
  kelmarsh.py    Zenodo download, Greenbyte CSV reader, Parquet cache, turbine metadata
  layout.py      local coordinates, bearings, IEC 61400-12-1 free-stream sectors
  turbine.py     Senvion MM92 power and thrust curves for PyWake
  wake.py        wind climate, wake models, AEP, sector losses, flow maps
  validation.py  SCADA record selection, site factors, binned normalised power, metrics
  shadow.py      sun position, analytic flicker model, brute-force check, expected case
  sunshine.py    Met Office station file, monthly sunshine fraction
  pipeline.py    the analysis steps
  plots.py       PNG charts and the GIF
  web.py         the Plotly page in docs/
  cli.py         command line
```

## Data and licences

- **Kelmarsh wind farm data**: C. Plumley and R. Takeuchi, Cubico Sustainable Investments,
  [doi:10.5281/zenodo.16807551](https://doi.org/10.5281/zenodo.16807551), licence
  [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/). Raw data are not stored in this repository.
- **Sunshine**: Met Office historic station data, Oxford. Contains Met Office data © Crown copyright,
  [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).
- **MM92 power curve**: Open Energy Platform wind turbine library (oedb), via windpowerlib.
- Code: MIT licence, see [LICENSE](LICENSE).
