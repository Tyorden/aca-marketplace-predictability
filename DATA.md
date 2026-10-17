# Data: sources, definitions and provenance

All inputs are public files that `scripts/00_build_from_public.py` downloads on first use and
caches in `data/raw_public/` (not committed). `data/provenance_public.md` records every URL,
download date, server file date, row count and SHA-256 of the cached rows.

## Sources

| Source | What is used | URL |
|---|---|---|
| CMS Health Insurance Exchange Public Use Files, plan year 2026: Plan Attributes PUF | the individual-market medical plans sold on the exchange, their metal level and plan type | https://download.cms.gov/marketplace-puf/2026/plan-attributes-puf.zip |
| CMS Health Insurance Exchange Public Use Files, plan year 2026: Service Area PUF | which counties each issuer's service areas cover | https://download.cms.gov/marketplace-puf/2026/service-area-puf.zip |
| American Community Survey 2019-2023 five-year estimates, table-based summary files, county rows (summary level 050) | 21 detailed tables: B27001, C27001A to C27001I, B27020, B18135, B27019, B27011, C27012, B27015, C27016, C27004 to C27007 | https://www2.census.gov/programs-surveys/acs/summary_file/2023/table-based-SF/data/5YRData/ |
| KFF State Health Facts, "State Health Insurance Marketplace Types, 2026" | the list of the 30 HealthCare.gov states (28 federally facilitated marketplaces plus Arkansas and Oregon on the federal platform); the builder checks the PUF state set against it | https://www.kff.org/affordable-care-act/state-indicator/state-health-insurance-marketplace-types/ |

The PUF landing page is https://www.cms.gov/marketplace/resources/data/public-use-files. Both
PUF files were dated 10 Aug 2026 by the server and downloaded on 12 Oct 2026.

## Sample

Every county of the 30 HealthCare.gov states in the ACS county file: 2,055 counties. Seven
counties have fewer than 500 residents (flagged, kept in the main sample, dropped in a
sensitivity check).

## Targets (county grain, from the two PUFs)

- A plan is an individual-market, non-dental standard component (14-character
  StandardComponentId; the Plan Attributes PUF carries one row per cost-sharing variant) sold on
  the exchange (QHPNonQHPTypeId "On the Exchange" or "Both") and open to adults (no plan in the
  2026 file is child-only). 4,044 plans.
- A plan is offered in a county when its service area (joined on StateCode, IssuerId and
  ServiceAreaId to the Service Area PUF's individual-market, non-dental rows) lists the county, in
  full or in part, or covers the entire state; 52 of the 6,752 individual-market medical
  service-area rows cover a whole state and are expanded to every county of the state.
- `plan_count`: distinct plans offered in the county (8 to 215, median 43).
- `metal_bronze_share`, `metal_silver_share`, `metal_gold_share`: shares of the county's plans by
  metal level; "Expanded Bronze" is folded into bronze (the metal level shown to shoppers);
  platinum and catastrophic counts and shares are also in `county_public.csv`.
- `ptype_ppo_share` and `any_ppo`: the PPO share of the county's plans and whether any PPO plan is
  offered; HMO, EPO, POS and indemnity counts and shares are also in `county_public.csv`.
- `issuer_count`: distinct issuers with an individual-market, non-dental service area covering the
  county (Service Area PUF alone; mean 3.71, maximum 13; 57 counties have a single issuer).
  `issuer_count_qhp` (distinct issuers among the counted plans) is identical in every county and
  serves as a check.
- `plan_count_statewide`: distinct plans offered anywhere in the county's state (used by the
  state-level analysis only).

## Features (county grain, from the ACS county rows)

Feature set F1 (44 columns, `scripts/10_prepare_modeling_data.py`): shares by age band, race and
Hispanic origin, household income bracket, ratio of income to poverty, educational attainment
(ages 26 and over), employment status and work experience (ages 19 to 64), nativity and
citizenship, sex and disability, each over its own universe; the uninsured rate; and log total
population. Feature set F2 adds four coverage-type shares (employer, direct purchase, Medicare,
Medicaid). The ACS vintage is the 2019-2023 release; `VINTAGE` in the builder selects it.

## Files

- `data/county_public.csv`: one row per county with the ACS counts, the derived shares and the
  targets (the builder's output).
- `data/modeling_table.csv`: the modeling table (county identifiers, population weight, the
  under-500 flag, F1 and F2 features, the seven targets, the two extra columns above).
- `data/provenance_public.md`: the provenance record written by the builder.
