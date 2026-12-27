"""The single authorized all-supported-issuer serving refit, after annual fits."""
from __future__ import annotations
import signal
import time
from . import common
from .common import BUILD, read,save,utc


def main():
    deadline = time.monotonic()+1800
    while not all((BUILD/"folds"/f"annual_{year}"/"NEURAL_COMPLETE.json").exists() for year in (2024,2025,2026)):
        if time.monotonic()>deadline:
            raise TimeoutError("Annual neural queue did not finish; serving fit not launched")
        time.sleep(5)
    refreshed = BUILD/"refreshed_source"
    source = refreshed if (refreshed/"QUALIFIED.json").exists() else common.SOURCE
    # A fresh process deliberately binds the frozen helpers to the selected
    # versioned source. No original module or source file is rewritten.
    common.SOURCE = source
    from . import refit
    refit.SOURCE = source
    if source==refreshed:
        refit.PHASE1 = refreshed
    folder = BUILD/"folds/serving"
    folder.mkdir(parents=True,exist_ok=True)
    common.configure_fold(folder)
    signal.signal(signal.SIGTERM,refit.stop)
    signal.signal(signal.SIGINT,refit.stop)
    plan = refit.fold_plan("serving")
    plan["source_version"] = source.name
    save(BUILD/"serving_source_selection.json",{"at":utc(),"source":str(source),
         "refreshed":source==refreshed,"last_session":read(source/"manifest.json")["sessions"][-1],
         "all_issuer_fit_is_separate_from_evaluated_annual_artifacts":True})
    refit.prepare(folder,plan)
    refit.train(folder,"mps")


if __name__=="__main__":
    main()
