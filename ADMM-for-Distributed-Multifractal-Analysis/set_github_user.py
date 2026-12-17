import argparse
import pathlib
import re

ap = argparse.ArgumentParser()
ap.add_argument("user")
ap.add_argument("--repo", default="ADMM-for-Distributed-Multifractal-Analysis")
a = ap.parse_args()
root = pathlib.Path(__file__).parent
pat = re.compile(r"github\.com/Sawon1234+/ADMM-for-Distributed-Multifractal-Analysis|github/Sawon1234+/ADMM-for-Distributed-Multifractal-Analysis")
for f in ["README.md", "PnP_MF_ADMM.ipynb", "CITATION.cff", "paper/main.tex"]:
    p = root / f
    if not p.exists():
        continue
    s = p.read_text()
    s2 = pat.sub(lambda m: m.group(0).split("/")[0] + f"/{a.user}/{a.repo}", s)
    s2 = s2.replace('GITHUB_REPO = "Sawon1234/ADMM-for-Distributed-Multifractal-Analysis"', f'GITHUB_REPO = "{a.user}/{a.repo}"')
    p.write_text(s2)
    print("updated", f)
