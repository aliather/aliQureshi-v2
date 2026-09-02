"""
01_data_processing.py

Parses the raw NLM/Indiana University Chest X-ray radiology report XML files
(one file per report, in the 'ecgen-radiology' folder extracted from
NLMCXR_reports.tgz) into a single flat CSV file suitable for modelling.

Only the FINDINGS and IMPRESSION fields are kept, per the project spec.
Reports missing either field are dropped.

Usage:
    python 01_data_processing.py --input_dir ecgen-radiology --output_csv reports_flat.csv
"""

import argparse
import csv
import glob
import xml.etree.ElementTree as ET


def extract_findings_impression(xml_path):
    """Return (findings, impression) strings from a single report XML file,
    or (None, None) if either field is missing/empty."""
    tree = ET.parse(xml_path)
    root = tree.getroot()

    abstract = root.find(".//Abstract")
    findings, impression = None, None

    if abstract is not None:
        for abstract_text in abstract.findall("AbstractText"):
            label = abstract_text.get("Label")
            text = abstract_text.text
            if label == "FINDINGS":
                findings = text
            elif label == "IMPRESSION":
                impression = text

    if findings and impression and findings.strip() and impression.strip():
        return findings.strip(), impression.strip()
    return None, None


def process_directory(input_dir, output_csv):
    xml_files = sorted(glob.glob(f"{input_dir}/*.xml"))
    rows = []
    dropped = 0

    for xml_path in xml_files:
        report_id = xml_path.split("/")[-1].replace(".xml", "")
        findings, impression = extract_findings_impression(xml_path)
        if findings and impression:
            rows.append({"id": report_id, "findings": findings, "impression": impression})
        else:
            dropped += 1

    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "findings", "impression"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Total XML files found: {len(xml_files)}")
    print(f"Usable report pairs written: {len(rows)}")
    print(f"Dropped (missing findings/impression): {dropped}")
    print(f"Output written to: {output_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process raw radiology report XMLs into a flat CSV.")
    parser.add_argument("--input_dir", default="ecgen-radiology", help="Directory containing report XML files")
    parser.add_argument("--output_csv", default="reports_flat.csv", help="Path to write the flat CSV file")
    args = parser.parse_args()

    process_directory(args.input_dir, args.output_csv)
