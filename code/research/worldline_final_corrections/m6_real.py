"""Reserved business cases/comparators and saved, past-only monitor states."""
from __future__ import annotations
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np

from .common import BASE,BUILD,M6,PROJECT,SOURCE,read,save,sha,utc
from worldline_final_build.inputs import InputSnapshot
from .monitor import ResponseMonitor


def main():
    assert (M6/"RESULTS.json").exists(),"Qualification must finish before financial interpretation"
    results = read(M6/"RESULTS.json")
    bank = read(M6/"query_bank.json")
    normal = read(BASE/"folds/serving/normalization.json")
    inputs = BUILD/"monitor_inputs"
    if not (inputs/"inputs/source.json").exists():
        import shutil
        from .source import DESTINATION
        shutil.copytree(DESTINATION,inputs/"inputs",dirs_exist_ok=True)
    snapshot = InputSnapshot(inputs/"inputs",normal)
    dummy = SimpleNamespace(source=snapshot,folder=inputs,
                            symbols={str(t):j for j,t in enumerate(snapshot.names)},
                            meta={"source_version":snapshot.meta["source_version"]})
    qualification = {"threshold":results["thresholds"]["BOCPD"],
                     "monitor_qualification":results["qualification"]["BOCPD"]["monitor_qualification"],
                     "results_sha256":sha(M6/"RESULTS.json")}
    monitor = ResponseMonitor(dummy,bank,qualification)
    register_path = PROJECT/"docs/research_examples/2026-11-16/final_campaign/M6_CASE_REGISTER.json"
    register = read(register_path)
    evidence_records = read(SOURCE/"fact_evidence.json")
    consumed_accessions = {r.get("accession") for r in evidence_records}
    records = []
    for case in register["cases"]:
        rows = []
        for ticker in (case["symbol"],case["control"]):
            # Fixed, symmetric end of the existing registered case inspection.
            event_index = int(np.searchsorted(snapshot.sessions,case["completion_date"]))
            end = min(event_index+180,len(snapshot.sessions)-1)
            asof = str(snapshot.sessions[end])
            receipt_path = M6/"financial"/f"{ticker}_{asof}.json"
            if receipt_path.exists():
                receipt = read(receipt_path)
            else:
                receipt = monitor.analyze(ticker,asof,save_directory=M6/"financial/states")
                save(receipt_path,receipt)
            rows.append({"ticker":ticker,"is_comparator":ticker==case["control"],"receipt":str(receipt_path.relative_to(PROJECT)),
                         "status":receipt["status"],"candidates":len(receipt.get("candidates",[])),
                         "economic_change_label":"unknown" if ticker==case["control"] else "dated acquisition completion only",
                         "population_sensitivity_case":False})
        records.append({"registered_economic_evidence":case,"financial_assessments":rows,
             "exact_accession_in_predictor_fact_evidence":case["accession"] in consumed_accessions,
             "evidence_independence":"separately registered completion document; common SEC/issuer source family; segment/product transformation not independently adjudicated",
             "automatic_business_identity_label":False})
    save(M6/"BUSINESS_EVIDENCE.json",{"at":utc(),"case_register_sha256":sha(register_path),"cases":records,
         "case_or_comparator_selection_changed":False,"chosen_using_new_alerts":False,
         "monitor_qualification":qualification["monitor_qualification"],"economic_identity_validated":False,
         "source_families_overlap_disclosed":True,"acquisition_is_not_response_ground_truth":True})


if __name__=="__main__":
    main()
