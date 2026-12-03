"""Merge matching JSWS and clinical records into one raw dataset."""

from pathlib import Path
import pandas as pd


root_dir = Path(__file__).resolve().parents[2]
output_dir = Path(__file__).resolve().parent
jsws_path = root_dir / "jsws_2.csv"
clinical_path = root_dir / "clinical-2.csv"


def normalize_name(values):
    """Normalize an ID or filename so matching is case- and extension-insensitive."""
    return (
        values.astype("string")
        .str.strip()
        .str.replace(r"^.*[\\/]", "", regex = True)
        .str.replace(r"\.[^.]+$", "", regex = True)
        .str.upper()
    )


def main():
    """Merge matching rows and write the combined CSV file."""
    jsws = pd.read_csv(jsws_path, dtype={"id": "string", "subset": "string"})
    clinical = pd.read_csv(clinical_path, dtype={"FILENAME": "string"})

    required_jsws_columns = {"id", "subset", "kl_grade"}
    required_clinical_columns = {"FILENAME"}
    missing_jsws = required_jsws_columns.difference(jsws.columns)
    missing_clinical = required_clinical_columns.difference(clinical.columns)
    if missing_jsws or missing_clinical:
        raise ValueError(
            "Missing required columns: "
            f"jsws_2.csv={sorted(missing_jsws)}, "
            f"clinical-2.csv={sorted(missing_clinical)}"
        )

    jsws["_merge_name"] = normalize_name(jsws["id"])
    clinical["_merge_name"] = normalize_name(clinical["FILENAME"])
    jsws = jsws.loc[jsws["_merge_name"].notna() & jsws["_merge_name"].ne("")]
    clinical = clinical.loc[
        clinical["_merge_name"].notna() & clinical["_merge_name"].ne("")
    ]

    for source_name, data in (("jsws_2.csv", jsws), ("clinical-2.csv", clinical)):
        duplicated = data["_merge_name"].duplicated(keep=False)
        if duplicated.any():
            names = data.loc[duplicated, "_merge_name"].drop_duplicates().tolist()
            raise ValueError(f"Duplicate names in {source_name}: {names[:10]}")

    # An inner join excludes records without a corresponding name in both files.
    merged = jsws.merge(
        clinical,
        on = "_merge_name",
        how = "inner",
        validate = "one_to_one",
        sort = False
    ).drop(columns = "_merge_name")

    output_dir.mkdir(parents=True, exist_ok=True)
    merged.to_csv(output_dir / "merged_data.csv", index=False)

    print(f"Matched rows: {len(merged)}")
    print(f"Unmatched JSWS rows: {len(jsws) - len(merged)}")
    print(f"Unmatched clinical rows: {len(clinical) - len(merged)}")
    print(f"Output directory: {output_dir}")


if __name__ == "__main__":
    main()