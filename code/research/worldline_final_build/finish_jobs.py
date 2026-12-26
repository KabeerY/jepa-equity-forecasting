"""Wait for finite fits, then finish independent scoring/evidence jobs and exit."""
from concurrent.futures import ThreadPoolExecutor
import subprocess
import sys
import time
from .common import BUILD,M6,save,utc


def worker(module,*args):
    path = BUILD/(module.rsplit(".",1)[-1]+"_final.log")
    with path.open("a") as log:
        result = subprocess.run([sys.executable,"-B","-m",module,*args],stdout=log,stderr=log,timeout=1800)
    if result.returncode:
        raise RuntimeError(f"{module} failed; see {path}")
    return module


def main():
    dependencies = [M6/"RESULTS.json",BUILD/"folds/serving/NEURAL_COMPLETE.json"]
    dependencies += [BUILD/"folds"/f"annual_{y}"/"ASSESSMENT_COMPLETE.json" for y in (2024,2025,2026)]
    deadline = time.monotonic()+1200
    while not all(path.exists() for path in dependencies):
        if time.monotonic()>deadline:
            raise TimeoutError("Final fit/test queue did not finish; follow-up jobs not launched")
        time.sleep(5)
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(worker,"worldline_final_build.assessment","serving"),
                   pool.submit(worker,"worldline_final_build.report"),
                   pool.submit(worker,"worldline_final_build.m6_real")]
        for future in futures:
            print({"completed":future.result()},flush=True)
    save(BUILD/"ALL_SCORING_JOBS_COMPLETE.json",{"at":utc(),"automatic_further_training":False,
          "finite_jobs_exited":True})


if __name__=="__main__":
    main()
