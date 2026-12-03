
import argparse
from pathlib import Path
import pandas as pd


def report_counts(stays, stage):
    """Report cohort size at each preprocessing stage."""

    print(f"\n{stage}")
    print("-" * 40)
    print("ICU stays:", stays["stay_id"].nunique())
    print("Hospital admissions:", stays["hadm_id"].nunique())
    print("Patients:", stays["subject_id"].nunique())


def build_cohort(mimic4_path):

    # 1. Read MIMIC-IV tables

    patients = pd.read_csv(
        mimic4_path / "hosp/patients.csv.gz"
    )

    admissions = pd.read_csv(
        mimic4_path / "hosp/admissions.csv.gz"
    )

    stays = pd.read_csv(
        mimic4_path / "icu/icustays.csv.gz"
    )

    # Convert date columns to datetime

    patients["dod"] = pd.to_datetime(patients["dod"])

    for col in ["admittime", "dischtime", "deathtime"]:
        admissions[col] = pd.to_datetime(admissions[col])

    for col in ["intime", "outtime"]:
        stays[col] = pd.to_datetime(stays[col])

    report_counts(stays, "1. INITIAL ICU COHORT")

    # 2. Approximate the original ICU transfer exclusion
    # MIMIC-IV does not contain first and last ward IDs.
    # Care-unit comparison is a provisional adaptation.

    stays = stays[
        stays["first_careunit"] == stays["last_careunit"]
    ].copy()

    report_counts(stays, "2. AFTER CARE UNIT EXCLUSION")

    # 3. Merge ICU stays with hospital admissions

    stays = stays.merge(
        admissions,
        on=["subject_id", "hadm_id"],
        how="inner",
        validate="many_to_one"
    )

    # 4. Merge patient demographics

    stays = stays.merge(
        patients,
        on="subject_id",
        how="inner",
        validate="many_to_one"
    )

    report_counts(stays, "3. AFTER TABLE MERGES")

    # 5. Retain one remaining ICU stay per admission

    stay_counts = stays.groupby(
        "hadm_id"
    )["stay_id"].transform("count")

    stays = stays[stay_counts == 1].copy()

    report_counts(stays, "4. AFTER SINGLE ICU STAY FILTER")

    # 6. Estimate age at ICU admission

    stays["age"] = (
        stays["anchor_age"]
        + stays["intime"].dt.year
        - stays["anchor_year"]
    )

    # 7. Reconstruct ICU mortality

    stays["mortality_inunit"] = (
        (
            (stays["dod"] >= stays["intime"])
            & (stays["dod"] <= stays["outtime"])
        )
        |
        (
            (stays["deathtime"] >= stays["intime"])
            & (stays["deathtime"] <= stays["outtime"])
        )
    ).astype(int)

    # 8. Reconstruct hospital mortality

    stays["mortality_inhospital"] = (
        (
            (stays["dod"] >= stays["admittime"])
            & (stays["dod"] <= stays["dischtime"])
        )
        |
        (
            (stays["deathtime"] >= stays["admittime"])
            & (stays["deathtime"] <= stays["dischtime"])
        )
    ).astype(int)

    stays["mortality"] = stays["mortality_inhospital"]

    # 9. Apply adult age eligibility

    stays = stays[stays["age"] >= 18].copy()

    report_counts(stays, "5. FINAL ADULT ICU COHORT")

    # 10. Validate cohort construction

    assert stays["stay_id"].is_unique
    assert stays["hadm_id"].is_unique
    assert (stays["age"] >= 18).all()

    # Compare reconstructed mortality with MIMIC-IV flag

    disagreements = (
        stays["mortality_inhospital"]
        != stays["hospital_expire_flag"]
    ).sum()

    print("\nMORTALITY VALIDATION")
    print("-" * 40)

    print(
        "Hospital deaths:",
        stays["mortality_inhospital"].sum()
    )

    print(
        "ICU deaths:",
        stays["mortality_inunit"].sum()
    )

    print(
        "MIMIC-IV hospital mortality flag:",
        stays["hospital_expire_flag"].sum()
    )

    print(
        "Mortality label disagreements:",
        disagreements
    )

    print("\nAGE SUMMARY")
    print("-" * 40)
    print(stays["age"].describe())

    return stays


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Construct MIMIC-IV root cohort"
    )

    parser.add_argument("mimic4_path", type=Path)
    parser.add_argument("output_path", type=Path)

    args = parser.parse_args()

    cohort = build_cohort(args.mimic4_path)

    args.output_path.mkdir(
        parents=True,
        exist_ok=True
    )

    cohort.to_csv(
        args.output_path / "all_stays.csv",
        index=False
    )

    print("\nCohort extraction complete.")
    print("Output:", args.output_path / "all_stays.csv")

