"""In-process CD and LM measurements. Run from the workspace root."""
import os
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[key]="1"
import json, platform, statistics, subprocess, time
import numpy as np
import scipy
from scipy.linalg.blas import dsyrk

def output(*args):
    return subprocess.check_output(args,text=True).strip()

levels=np.loadtxt("benchmarks/gdp.csv",delimiter=",",skiprows=1,usecols=2).reshape(-1,65)
x=np.diff(np.log(levels),axis=1)
x-=x.mean(axis=1,keepdims=True)
x/=np.linalg.norm(x,axis=1,keepdims=True)
x.tofile("target/rows.bin")
n,t=x.shape
indices=np.tril_indices(n,-1)
scale=np.sqrt(t/len(indices[0]))
def python_kernel():
    r=dsyrk(1.,x.T,trans=1,lower=1)[indices]
    return r.sum()*scale, r@r*t

def measure():
    for i in range(12):
        start=time.perf_counter_ns()
        for _ in range(100):
            cd,lm=python_kernel()
        elapsed=(time.perf_counter_ns()-start)/100
        if i>=3:
            yield elapsed,cd,lm

result={"kernel":"Pesaran CD and Breusch-Pagan LM, normalized log GDP differences",
        "shape":[n,t],"warmups":3,"iterations_per_sample":100,
        "host":platform.platform(),"cpu":platform.processor() or platform.machine(),
        "rust":output("rustc","-V"),"clang":output("clang","--version").splitlines()[0],
        "python":platform.python_version(),"numpy":np.__version__,"scipy":scipy.__version__,
        "measurements":{}}
if platform.system()=="Darwin":
    result["cpu"]=output("sysctl","-n","machdep.cpu.brand_string")
reference=python_kernel()
# Match the native reduction order exactly in a separate NumPy cross-check.
products=(x[indices[0]]*x[indices[1]]).reshape(-1,8,8)
lanes=np.add.accumulate(products,axis=1)[:,-1,:]
rho=np.add.accumulate(lanes,axis=1)[:,-1]
ordered=(np.add.accumulate(rho)[-1]*scale,np.add.accumulate(rho*rho)[-1]*t)
result["ordered_numpy_hex"]=[float(v).hex() for v in ordered]
for key,binary in [("rust","target/release/kernel"),("clang","target/reference"),("scipy",None)]:
    samples=list(measure()) if binary is None else [list(map(float,row.split())) for row in output(binary).splitlines()]
    assert len(samples)==9
    times=[]
    for ns,cd,lm in samples:
        np.testing.assert_allclose([cd,lm],reference,rtol=2e-13,atol=1e-11)
        if binary:
            assert [float(v).hex() for v in (cd,lm)]==result["ordered_numpy_hex"]
        checksum=f"{cd:.7f}/{lm:.7f}"
        assert checksum==result.setdefault("checksum",checksum)
        times.append(ns)
    result["measurements"][key]=dict(samples_ns=times,median_ns=statistics.median(times),cd=cd,lm=lm)
for row in result["measurements"].values():
    row["rust_speedup"]=row["median_ns"]/result["measurements"]["rust"]["median_ns"]
with open("benchmarks/results.json","w") as f:
    print(json.dumps(result,indent=2),file=f)
print(result["measurements"])

# Keep the displayed table tied to the same run as the JSON receipt.
from pathlib import Path
readme=Path("README.md")
before,rest=readme.read_text().split("<!-- measurements -->")
_,after=rest.split("<!-- end measurements -->")
rows=["","| Implementation | Median µs | Rust speedup |","|---|---:|---:|"]
for key,label in (("rust","Rust release"),("clang","Clang -O3"),("scipy","Python / SciPy DSYRK")):
    row=result["measurements"][key]
    rows.append(f"| {label} | {row['median_ns']/1000:.3f} | {row['rust_speedup']:.2f}× |")
readme.write_text(before+"<!-- measurements -->\n"+"\n".join(rows)+"\n<!-- end measurements -->"+after)
