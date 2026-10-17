#!/usr/bin/env python3
"""00_build_from_public.py: build the county analysis file for "Can Demographics Predict the
Insurance Market?" from public files only (Path B rebuild, 2026-10-12).

Everything this script reads is downloaded from cms.gov and census.gov on first use and cached
in data/raw_public/ (never deposited; a fresh clone downloads the same files from the URLs
below). There is no other input.

Inputs
------
CMS Marketplace Public Use Files, plan year 2026 (landing page:
https://www.cms.gov/marketplace/resources/data/public-use-files):
  Plan Attributes PUF   https://download.cms.gov/marketplace-puf/2026/plan-attributes-puf.zip
  Service Area PUF      https://download.cms.gov/marketplace-puf/2026/service-area-puf.zip
The PUFs cover the states whose issuers file qualified-health-plan data with CMS: the
Federally-facilitated Exchange states and the state-based exchanges on the federal platform
(SBE-FP), that is, every state whose residents enroll through HealthCare.gov. For plan year
2026 that is 30 states (28 FFM plus Arkansas and Oregon as SBE-FP; KFF State Health Facts,
"State Health Insurance Marketplace Types, 2026",
https://www.kff.org/affordable-care-act/state-indicator/state-health-insurance-marketplace-types/).
The script checks that the PUF state set equals HEALTHCARE_GOV_STATES.

ACS five-year estimates, table-based summary files (detailed tables), county rows
(summary level 050):
  B27001   coverage status by sex by age (9 age bands)      -> age, sex, totals, uninsured
  C27001A-I coverage status by age by race / Hispanic origin -> race and ethnicity
  B27020   coverage status by citizenship status            -> nativity and citizenship
  B18135   age by disability status by coverage status      -> disability
  B27019   coverage status by age by educational attainment -> education, ages 26+
  B27011   coverage status by employment status, ages 19-64 -> employment
  C27012   coverage status by work experience, ages 19-64   -> work experience
  B27015   coverage status by household income              -> household income
  C27016   coverage status by ratio of income to poverty    -> poverty bands
  C27004-C27007  employer, direct-purchase, Medicare, Medicaid coverage by sex by age
Subject table S2701 (Selected Characteristics of Health Insurance Coverage) is the Census
Bureau's presentation of exactly these detailed tables; each feature is rebuilt here from
its source table's county rows.

Targets (county grain)
----------------------
A plan is an individual-market, non-dental standard component (14-character
StandardComponentId; the PUF carries one row per cost-sharing variant) that is sold on the
exchange (QHPNonQHPTypeId "On the Exchange" or "Both") and that adults may buy
(ChildOnlyOffering is not "Allows Child-Only"; see INCLUDE_CHILD_ONLY). A plan is offered in a
county when its service area (join on StateCode, IssuerId, ServiceAreaId to the Service Area
PUF's individual-market, non-dental rows) lists the county, in full or in part, or covers the
entire state. Per county:
  plan_count            distinct plans offered in the county
  metal_*_count/_share  by MetalLevel; "Expanded Bronze" is folded into bronze (the metal level
                        the marketplace shows shoppers); catastrophic and platinum kept
  ptype_*_count/_share  by PlanType (HMO, PPO, EPO, POS, Indemnity)
  any_ppo               1 if at least one PPO plan is offered
  issuer_count          distinct IssuerId with an individual-market, non-dental service area
                        covering the county (the Service Area PUF alone)
  issuer_count_qhp      distinct IssuerId among the plans counted in plan_count (check column)
  plan_count_statewide  distinct plans offered anywhere in the county's state
The county universe is every county of the 30 states in the ACS county file (2,055 counties).

Outputs
-------
data/county_public.csv       one row per county: ACS counts, derived shares, targets
data/provenance_public.md    URLs, download dates, file hashes, row counts, filters

VINTAGE is the end year of the five-year ACS release (2023 = 2019-2023 estimates);
PLAN_YEAR selects the PUF plan year.

Usage: python3 00_build_from_public.py   (any working directory; paths are relative to this file)
"""
import hashlib
import io
import os
import sys
import urllib.request
import zipfile
from datetime import date

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------- settings
PLAN_YEAR = 2026
VINTAGE = 2023                      # ACS five-year release end year: 2023 -> 2019-2023
INCLUDE_CHILD_ONLY = False          # count child-only plans as plans on offer?

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.normpath(os.path.join(HERE, "..", "data"))
RAW = os.path.join(DATA, "raw_public")
PUF_URL = "https://download.cms.gov/marketplace-puf/{y}/{name}-puf.zip"
SF_URL = ("https://www2.census.gov/programs-surveys/acs/summary_file/{v}/table-based-SF/"
          "data/5YRData/acsdt5y{v}-{t}.dat")
COUNTY_PREFIX = b"0500000US"        # GEO_ID prefix of county rows (summary level 050)

# The 30 states whose residents enroll through HealthCare.gov in plan year 2026 (28 FFM states
# plus AR and OR, state-based exchanges on the federal platform), per KFF State Health Facts,
# "State Health Insurance Marketplace Types, 2026". The CMS PUFs cover exactly these states.
HEALTHCARE_GOV_STATES = [
    "AK", "AL", "AR", "AZ", "DE", "FL", "HI", "IA", "IN", "KS", "LA", "MI",
    "MO", "MS", "MT", "NC", "ND", "NE", "NH", "OH", "OK", "OR", "SC", "SD",
    "TN", "TX", "UT", "WI", "WV", "WY",
]

STATES = {  # FIPS -> (postal code, name); 72 (Puerto Rico) is excluded below
    "01": ("AL", "Alabama"), "02": ("AK", "Alaska"), "04": ("AZ", "Arizona"),
    "05": ("AR", "Arkansas"), "06": ("CA", "California"), "08": ("CO", "Colorado"),
    "09": ("CT", "Connecticut"), "10": ("DE", "Delaware"), "11": ("DC", "District of Columbia"),
    "12": ("FL", "Florida"), "13": ("GA", "Georgia"), "15": ("HI", "Hawaii"), "16": ("ID", "Idaho"),
    "17": ("IL", "Illinois"), "18": ("IN", "Indiana"), "19": ("IA", "Iowa"), "20": ("KS", "Kansas"),
    "21": ("KY", "Kentucky"), "22": ("LA", "Louisiana"), "23": ("ME", "Maine"), "24": ("MD", "Maryland"),
    "25": ("MA", "Massachusetts"), "26": ("MI", "Michigan"), "27": ("MN", "Minnesota"),
    "28": ("MS", "Mississippi"), "29": ("MO", "Missouri"), "30": ("MT", "Montana"),
    "31": ("NE", "Nebraska"), "32": ("NV", "Nevada"), "33": ("NH", "New Hampshire"),
    "34": ("NJ", "New Jersey"), "35": ("NM", "New Mexico"), "36": ("NY", "New York"),
    "37": ("NC", "North Carolina"), "38": ("ND", "North Dakota"), "39": ("OH", "Ohio"),
    "40": ("OK", "Oklahoma"), "41": ("OR", "Oregon"), "42": ("PA", "Pennsylvania"),
    "44": ("RI", "Rhode Island"), "45": ("SC", "South Carolina"), "46": ("SD", "South Dakota"),
    "47": ("TN", "Tennessee"), "48": ("TX", "Texas"), "49": ("UT", "Utah"), "50": ("VT", "Vermont"),
    "51": ("VA", "Virginia"), "53": ("WA", "Washington"), "54": ("WV", "West Virginia"),
    "55": ("WI", "Wisconsin"), "56": ("WY", "Wyoming"),
}
POSTAL_TO_FIPS = {p: f for f, (p, _) in STATES.items()}

ACS_TABLES = ["b27001", "c27001a", "c27001b", "c27001c", "c27001d", "c27001e", "c27001f",
              "c27001g", "c27001h", "c27001i", "b27020", "b18135", "b27019", "b27011",
              "c27012", "b27015", "c27016", "c27004", "c27005", "c27006", "c27007"]

PROV = []   # provenance lines


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ----------------------------------------------------------------------------- download
def fetch_puf(name):
    """Download one PUF zip (cached) and return its CSV as a string-typed DataFrame."""
    os.makedirs(RAW, exist_ok=True)
    path = os.path.join(RAW, f"{name}-puf-{PLAN_YEAR}.zip")
    url = PUF_URL.format(y=PLAN_YEAR, name=name)
    if not os.path.exists(path):
        print(f"downloading {url}")
        with urllib.request.urlopen(url, timeout=300) as resp, open(path + ".part", "wb") as out:
            out.write(resp.read())
            last_mod = resp.headers.get("Last-Modified", "")
        os.replace(path + ".part", path)
        with open(path + ".meta", "w") as f:
            f.write(f"downloaded {date.today().isoformat()}; Last-Modified {last_mod}\n")
    meta = open(path + ".meta").read().strip() if os.path.exists(path + ".meta") else ""
    with zipfile.ZipFile(path) as zf:
        member = [n for n in zf.namelist() if n.lower().endswith(".csv")][0]
        with zf.open(member) as f:
            df = pd.read_csv(io.TextIOWrapper(f, "utf-8-sig"), dtype=str, low_memory=False)
    PROV.append(f"- {name} PUF: {url}; {meta}; member {member}; {len(df):,} rows; "
                f"sha256 {sha256(path)}")
    return df


def fetch_rows(table, prefix, tag):
    """Return the rows of one ACS summary-file table whose GEO_ID starts with `prefix`,
    indexed by the geography code at the end of GEO_ID. Streams the file from census.gov
    once and caches the selected rows in data/raw_public/."""
    os.makedirs(RAW, exist_ok=True)
    path = os.path.join(RAW, f"acsdt5y{VINTAGE}-{table}_{tag}.dat")
    url = SF_URL.format(v=VINTAGE, t=table)
    if not os.path.exists(path):
        print(f"downloading {url}")
        tmp = path + ".part"
        with urllib.request.urlopen(url, timeout=900) as resp, open(tmp, "wb") as out:
            last_mod = resp.headers.get("Last-Modified", "")
            first = True
            for line in resp:
                if first or line.startswith(prefix):
                    out.write(line)
                first = False
        os.replace(tmp, path)
        with open(path + ".meta", "w") as f:
            f.write(f"downloaded {date.today().isoformat()}; Last-Modified {last_mod}\n")
    meta = open(path + ".meta").read().strip() if os.path.exists(path + ".meta") else ""
    df = pd.read_csv(path, sep="|", dtype={"GEO_ID": str})
    for c in df.columns[1:]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df.index = df["GEO_ID"].str[-5:].rename(tag)
    PROV.append(f"- ACS {table.upper()}: {url}; {meta}; {len(df):,} {tag} rows kept; "
                f"sha256 of the kept rows {sha256(path)}")
    return df.drop(columns=["GEO_ID"])


# ----------------------------------------------------------------------------- ACS columns
def build_county_table():
    T = {t: fetch_rows(t, COUNTY_PREFIX, "county") for t in ACS_TABLES}
    idx = T["b27001"].index
    for t, d in T.items():
        assert d.index.equals(idx), f"{t}: county rows differ from B27001"

    def E(table, *lines):
        d = T[table]
        return sum(d[f"{table.upper()}_E{n:03d}"] for n in lines)

    out = {}
    # --- age bands (B27001: male lines 3,6,...,27; female 31,34,...,55; "no coverage" = band + 2)
    bands = ["Under 6", "6-18", "19-25", "26-34", "35-44", "45-54", "55-64", "65-74", "75+"]
    male = [3 + 3 * i for i in range(9)]
    female = [31 + 3 * i for i in range(9)]
    for b, m, f_ in zip(bands, male, female):
        out[f"Population {b}"] = E("b27001", m, f_)
        out[f"Uninsured {b}"] = E("b27001", m + 2, f_ + 2)
    out["Total Population"] = E("b27001", 1)
    out["Uninsured Count"] = sum(out[f"Uninsured {b}"] for b in bands)
    out["Insured Count"] = out["Total Population"] - out["Uninsured Count"]
    assert (out["Insured Count"] == sum(E("b27001", m + 1, f_ + 1)
                                        for m, f_ in zip(male, female))).all()
    out["Population Under 19"] = out["Population Under 6"] + out["Population 6-18"]
    out["Population 19-64"] = sum(out[f"Population {b}"] for b in bands[2:7])
    out["Population 65+"] = out["Population 65-74"] + out["Population 75+"]
    out["Uninsured 19-64"] = sum(out[f"Uninsured {b}"] for b in bands[2:7])
    # --- sex
    out["Population Male"] = E("b27001", 2)
    out["Population Female"] = E("b27001", 30)
    # --- race and Hispanic origin (C27001A-I: total line 1)
    for suffix, name in [("a", "White"), ("b", "Black"), ("c", "AIAN"), ("d", "Asian"),
                         ("e", "NHOPI"), ("f", "Other Race"), ("g", "Two+ Races"),
                         ("i", "Hispanic"), ("h", "White Non-Hispanic")]:
        out[f"Population {name}"] = E(f"c27001{suffix}", 1)
    # --- nativity and citizenship (B27020)
    out["Population Native Born"] = E("b27020", 2)
    out["Population Foreign Born"] = E("b27020", 7)
    out["Population Naturalized"] = E("b27020", 8)
    out["Population Not Citizen"] = E("b27020", 13)
    # --- disability (B18135: three age blocks)
    out["Population with Disability"] = E("b18135", 3, 14, 25)
    out["Population No Disability"] = E("b18135", 8, 19, 30)
    # --- education, ages 26 and over (B27019: 26-64 block and 65+ block)
    out["Education Universe (26+)"] = E("b27019", 1)
    for name, a, b in [("Less Than HS", 3, 24), ("HS Graduate", 8, 29),
                       ("Some College", 13, 34), ("Bachelors+", 18, 39)]:
        out[f"Pop {name} (26+)"] = E("b27019", a, b)
    # --- employment status, ages 19-64 (B27011)
    out["Employed (19-64)"] = E("b27011", 3)
    out["Unemployed (19-64)"] = E("b27011", 8)
    out["Not in Labor Force (19-64)"] = E("b27011", 13)
    assert (out["Population 19-64"] == E("b27011", 1)).all(), "B27011 universe differs"
    # --- work experience, ages 19-64 (C27012)
    out["Worked Full-Time (19-64)"] = E("c27012", 2)
    out["Worked Part-Time (19-64)"] = E("c27012", 9)
    out["Did Not Work (19-64)"] = E("c27012", 16)
    assert (out["Population 19-64"] == E("c27012", 1)).all(), "C27012 universe differs"
    # --- household income (B27015; universe: civilian population in households)
    out["Household Population"] = E("b27015", 1)
    for name, line in [("<$25K", 2), ("$25K-$50K", 7), ("$50K-$75K", 12),
                       ("$75K-$100K", 17), ("$100K+", 22)]:
        out[f"Income {name}"] = E("b27015", line)
    # --- ratio of income to poverty (C27016: bands under 1.00, 1.00-1.37, 1.38-1.99,
    #     2.00-3.99, 4.00+, each with three age groups)
    out["Poverty Universe"] = E("c27016", 1)
    out["<100% FPL"] = E("c27016", 2)
    out["<138% FPL"] = E("c27016", 2) + E("c27016", 12)
    out["138-399% FPL"] = E("c27016", 22) + E("c27016", 32)
    out["400%+ FPL"] = E("c27016", 42)
    assert ((out["<138% FPL"] + out["138-399% FPL"] + out["400%+ FPL"])
            == out["Poverty Universe"]).all()
    # --- coverage types (alone or in combination), ages summed over the three age groups
    for table, name in [("c27004", "Employer Insurance Count"), ("c27005", "Direct Purchase Count"),
                        ("c27006", "Medicare Count"), ("c27007", "Medicaid Count")]:
        out[name] = E(table, 4, 7, 10, 14, 17, 20)
    return pd.DataFrame(out, index=idx)


def add_shares(c):
    """Feature definitions: each share over its own universe."""
    tp = c["Total Population"].replace(0, np.nan)
    c["uninsured_rate"] = c["Uninsured Count"] / tp
    c["log_population"] = np.log(tp)
    c["flag_pop_lt500"] = (c["Total Population"] < 500).astype(int)
    shares = [
        ("age_under6_sh", "Population Under 6", "Total Population"),
        ("age_6_18_sh", "Population 6-18", "Total Population"),
        ("age_19_25_sh", "Population 19-25", "Total Population"),
        ("age_26_34_sh", "Population 26-34", "Total Population"),
        ("age_35_44_sh", "Population 35-44", "Total Population"),
        ("age_45_54_sh", "Population 45-54", "Total Population"),
        ("age_55_64_sh", "Population 55-64", "Total Population"),
        ("age_65_74_sh", "Population 65-74", "Total Population"),
        ("age_75plus_sh", "Population 75+", "Total Population"),
        ("race_white_nh_sh", "Population White Non-Hispanic", "Total Population"),
        ("race_black_sh", "Population Black", "Total Population"),
        ("race_aian_sh", "Population AIAN", "Total Population"),
        ("race_asian_sh", "Population Asian", "Total Population"),
        ("race_nhopi_sh", "Population NHOPI", "Total Population"),
        ("race_other_race_sh", "Population Other Race", "Total Population"),
        ("race_two_plus_sh", "Population Two+ Races", "Total Population"),
        ("race_hispanic_sh", "Population Hispanic", "Total Population"),
        ("cit_native_born_sh", "Population Native Born", "Total Population"),
        ("cit_foreign_born_sh", "Population Foreign Born", "Total Population"),
        ("cit_naturalized_sh", "Population Naturalized", "Total Population"),
        ("cit_noncitizen_sh", "Population Not Citizen", "Total Population"),
        ("edu_lt_hs_sh", "Pop Less Than HS (26+)", "Education Universe (26+)"),
        ("edu_hs_sh", "Pop HS Graduate (26+)", "Education Universe (26+)"),
        ("edu_some_college_sh", "Pop Some College (26+)", "Education Universe (26+)"),
        ("edu_bachelors_plus_sh", "Pop Bachelors+ (26+)", "Education Universe (26+)"),
        ("emp_employed_sh", "Employed (19-64)", "Population 19-64"),
        ("emp_unemployed_sh", "Unemployed (19-64)", "Population 19-64"),
        ("emp_nilf_sh", "Not in Labor Force (19-64)", "Population 19-64"),
        ("work_fulltime_sh", "Worked Full-Time (19-64)", "Population 19-64"),
        ("work_parttime_sh", "Worked Part-Time (19-64)", "Population 19-64"),
        ("work_no_work_sh", "Did Not Work (19-64)", "Population 19-64"),
        ("inc_lt25k_sh", "Income <$25K", "Household Population"),
        ("inc_25_50k_sh", "Income $25K-$50K", "Household Population"),
        ("inc_50_75k_sh", "Income $50K-$75K", "Household Population"),
        ("inc_75_100k_sh", "Income $75K-$100K", "Household Population"),
        ("inc_100k_plus_sh", "Income $100K+", "Household Population"),
        ("fpl_lt100_sh", "<100% FPL", "Poverty Universe"),
        ("fpl_lt138_sh", "<138% FPL", "Poverty Universe"),
        ("fpl_138_399_sh", "138-399% FPL", "Poverty Universe"),
        ("fpl_400plus_sh", "400%+ FPL", "Poverty Universe"),
        ("cov_employer_sh", "Employer Insurance Count", "Total Population"),
        ("cov_direct_purchase_sh", "Direct Purchase Count", "Total Population"),
        ("cov_medicare_sh", "Medicare Count", "Total Population"),
        ("cov_medicaid_sh", "Medicaid Count", "Total Population"),
    ]
    for name, num, den in shares:
        c[name] = c[num] / c[den].replace(0, np.nan)
    c["female_sh"] = c["Population Female"] / (c["Population Male"] + c["Population Female"]).replace(0, np.nan)
    c["disability_sh"] = c["Population with Disability"] / (
        c["Population with Disability"] + c["Population No Disability"]).replace(0, np.nan)
    return c


# ----------------------------------------------------------------------------- targets
METALS = {"Bronze": "bronze", "Expanded Bronze": "bronze", "Silver": "silver", "Gold": "gold",
          "Platinum": "platinum", "Catastrophic": "catastrophic"}
PTYPES = {"HMO": "hmo", "PPO": "ppo", "EPO": "epo", "POS": "pos", "Indemnity": "indemnity"}


def build_targets(county_index, state_of_county):
    pa = fetch_puf("plan-attributes")
    sa = fetch_puf("service-area")
    puf_states = sorted(set(pa["StateCode"]) | set(sa["StateCode"]))
    assert puf_states == sorted(HEALTHCARE_GOV_STATES), \
        f"PUF states {puf_states} differ from HEALTHCARE_GOV_STATES"

    # plans: individual market, medical, sold on the exchange, one row per standard component
    med = pa[(pa["MarketCoverage"] == "Individual") & (pa["DentalOnlyPlan"] == "No")]
    n_med = med["StandardComponentId"].nunique()
    qhp = med[med["QHPNonQHPTypeId"].isin(["On the Exchange", "Both"])]
    n_qhp = qhp["StandardComponentId"].nunique()
    if not INCLUDE_CHILD_ONLY:
        qhp = qhp[qhp["ChildOnlyOffering"] != "Allows Child-Only"]
    plans = qhp.drop_duplicates("StandardComponentId")[
        ["StateCode", "IssuerId", "StandardComponentId", "ServiceAreaId", "MetalLevel", "PlanType"]].copy()
    assert plans["MetalLevel"].isin(METALS).all(), sorted(plans["MetalLevel"].unique())
    assert plans["PlanType"].isin(PTYPES).all(), sorted(plans["PlanType"].unique())
    plans["metal"] = plans["MetalLevel"].map(METALS)
    plans["ptype"] = plans["PlanType"].map(PTYPES)
    PROV.append(f"- plan universe: {n_med:,} individual-market medical standard components, "
                f"{n_qhp:,} sold on the exchange, {len(plans):,} after "
                f"{'keeping' if INCLUDE_CHILD_ONLY else 'removing'} child-only plans")

    # service areas: individual market, medical; one (state, issuer, service area, county) per row
    sa_med = sa[(sa["MarketCoverage"] == "Individual") & (sa["DentalOnlyPlan"] == "No")].copy()
    counties_of_state = {}
    for fips, st in state_of_county.items():
        counties_of_state.setdefault(st, []).append(fips)
    rows = []
    n_statewide = 0
    for r in sa_med.itertuples(index=False):
        if r.CoverEntireState == "Yes" or pd.isna(r.County):
            n_statewide += 1
            for fips in counties_of_state[r.StateCode]:
                rows.append((r.StateCode, r.IssuerId, r.ServiceAreaId, fips))
        else:
            rows.append((r.StateCode, r.IssuerId, r.ServiceAreaId, str(r.County).zfill(5)))
    pairs = pd.DataFrame(rows, columns=["StateCode", "IssuerId", "ServiceAreaId", "county_fips"]) \
        .drop_duplicates()
    unknown = sorted(set(pairs["county_fips"]) - set(county_index))
    assert not unknown, f"service-area county codes absent from the ACS county file: {unknown}"
    PROV.append(f"- service areas: {len(sa_med):,} individual-market medical rows "
                f"({n_statewide} whole-state rows expanded to every county of the state); "
                f"{len(pairs):,} (issuer, service area, county) pairs")

    # issuer_count: distinct issuers with a service area covering the county (Service Area PUF alone)
    issuer = pairs.drop_duplicates(["IssuerId", "county_fips"]).groupby("county_fips").size()

    # plan-county pairs
    pc = plans.merge(pairs, on=["StateCode", "IssuerId", "ServiceAreaId"], how="left")
    unmatched = pc[pc["county_fips"].isna()]["StandardComponentId"].unique()
    assert len(unmatched) == 0, f"{len(unmatched)} plans have no service-area rows: {unmatched[:5]}"
    pc = pc.drop_duplicates(["StandardComponentId", "county_fips"])

    t = pd.DataFrame(index=pd.Index(sorted(county_index), name="county_fips"))
    t["plan_count"] = pc.groupby("county_fips").size()
    for key in ["bronze", "silver", "gold", "platinum", "catastrophic"]:
        t[f"metal_{key}_count"] = pc[pc["metal"] == key].groupby("county_fips").size()
    for key in ["hmo", "ppo", "epo", "pos", "indemnity"]:
        t[f"ptype_{key}_count"] = pc[pc["ptype"] == key].groupby("county_fips").size()
    t = t.fillna(0).astype(int)
    for key in ["bronze", "silver", "gold", "platinum", "catastrophic"]:
        t[f"metal_{key}_share"] = t[f"metal_{key}_count"] / t["plan_count"].replace(0, np.nan)
    for key in ["hmo", "ppo", "epo", "pos", "indemnity"]:
        t[f"ptype_{key}_share"] = t[f"ptype_{key}_count"] / t["plan_count"].replace(0, np.nan)
    t["any_ppo"] = (t["ptype_ppo_count"] > 0).astype(int)
    t["issuer_count"] = issuer.reindex(t.index).fillna(0).astype(int)
    t["issuer_count_qhp"] = pc.drop_duplicates(["IssuerId", "county_fips"]).groupby("county_fips").size() \
        .reindex(t.index).fillna(0).astype(int)
    statewide = plans.groupby("StateCode")["StandardComponentId"].nunique()
    t["plan_count_statewide"] = pd.Series(state_of_county).reindex(t.index).map(statewide).astype(int)
    return t


# ----------------------------------------------------------------------------- main
def main():
    c = build_county_table()
    c = c[c.index.str[:2] != "72"]
    c.insert(0, "state_code", c.index.str[:2].map(lambda s: STATES[s][0]))
    c.insert(1, "state_name", c.index.str[:2].map(lambda s: STATES[s][1]))
    print(f"ACS {VINTAGE - 4}-{VINTAGE}: {len(c)} county rows outside Puerto Rico")
    c = c[c["state_code"].isin(HEALTHCARE_GOV_STATES)].copy()
    print(f"counties in the {len(HEALTHCARE_GOV_STATES)} HealthCare.gov states: {len(c)}")
    c = add_shares(c)

    t = build_targets(list(c.index), c["state_code"].to_dict())
    c = c.join(t, how="left")
    assert c["plan_count"].notna().all()
    c.index.name = "county_fips"
    c = c.reset_index()
    out = os.path.join(DATA, "county_public.csv")
    c.to_csv(out, index=False)

    # summary
    g = c.groupby("state_code")
    summ = pd.DataFrame({
        "counties": g.size(),
        "plans_min": g["plan_count"].min(), "plans_median": g["plan_count"].median(),
        "plans_max": g["plan_count"].max(), "plans_distinct": g["plan_count"].nunique(),
        "plans_statewide": g["plan_count_statewide"].first(),
        "issuers_mean": g["issuer_count"].mean().round(2),
        "issuers_distinct": g["issuer_count"].nunique(),
        "ppo_share_mean": g["ptype_ppo_share"].mean().round(3),
    })
    pd.set_option("display.width", 200)
    print(summ.to_string())
    n_vary = int((summ["plans_distinct"] > 1).sum())
    print(f"plan_count varies within {n_vary} of {len(summ)} states; "
          f"issuer_count varies within {int((summ['issuers_distinct'] > 1).sum())}")
    print(f"zero-plan counties: {int((c['plan_count'] == 0).sum())}; "
          f"issuer_count == issuer_count_qhp in {int((c['issuer_count'] == c['issuer_count_qhp']).sum())} "
          f"of {len(c)} counties")
    print(f"total population {int(c['Total Population'].sum()):,}; counties under 500 people: "
          f"{int(c['flag_pop_lt500'].sum())}")

    prov = [f"# Provenance of the public build (data/county_public.csv), run {date.today().isoformat()}",
            "", "Built by scripts/00_build_from_public.py from the files below, all public; the raw",
            "downloads are cached in data/raw_public/ and are not deposited.", "",
            "## Files"] + PROV + [
            "", "## Rules",
            f"- plan year {PLAN_YEAR}; ACS {VINTAGE - 4}-{VINTAGE} five-year estimates, county rows",
            f"- states: the {len(HEALTHCARE_GOV_STATES)} HealthCare.gov states of plan year {PLAN_YEAR} "
            "(28 FFM plus AR and OR as SBE-FP; KFF State Health Facts, State Health Insurance "
            "Marketplace Types, 2026); the PUF state set was checked against this list",
            "- a plan is an individual-market, non-dental standard component sold on the exchange "
            f"({'including' if INCLUDE_CHILD_ONLY else 'excluding'} child-only plans); it is offered in a "
            "county when its service area lists the county (in full or in part) or covers the whole state",
            "- Expanded Bronze is folded into bronze; metal and plan-type shares are over plan_count",
            "- issuer_count: distinct issuers with an individual-market, non-dental service area covering "
            "the county (Service Area PUF alone); issuer_count_qhp: distinct issuers among the counted plans",
            "- features: each share over its own universe (total population, ages 19-64, ages 26 and over, "
            "household population, poverty universe); log_population is the log of the total population",
            "", "## Counts",
            f"- counties {len(c):,}; states {c['state_code'].nunique()}; "
            f"plan_count varies within {n_vary} of {len(summ)} states",
            f"- plan_count min {int(c['plan_count'].min())}, median {c['plan_count'].median():.0f}, "
            f"max {int(c['plan_count'].max())}; issuer_count mean {c['issuer_count'].mean():.2f}, "
            f"max {int(c['issuer_count'].max())}",
            ]
    with open(os.path.join(DATA, "provenance_public.md"), "w") as f:
        f.write("\n".join(prov) + "\n")
    print("wrote", out, "and data/provenance_public.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
