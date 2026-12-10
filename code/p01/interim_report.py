"""Emit the W150 checkpoint only after all six detectors cover both frozen pools."""
import json
import time
from datetime import datetime

from final_report import REPORT, gate_header, table
from generate import RUN, rows


def main():
    m=json.loads((REPORT/"metrics.json").read_text())
    records=[]
    for ds,n in (("RAID",299),("HC3",300)):
        detectors=m["deployment"][ds]["W150"]["detectors"]
        if set(detectors)!={"D1","D2","D3","D4","S1","S2"}:
            raise ValueError(f"Missing detector for {ds}")
        for det,r in sorted(detectors.items()):
            if (r["n_common"]!=n or any(r[field]!=len(rows(RUN/f"splits/{ds}-{cond}.jsonl"))
                     for field,cond in (("calibration_n","calibration"),("human_n","human_test")))):
                raise ValueError(f"Incomplete stage 1: {ds} {det}")
            records.append(dict(dataset=ds,detector=det,common=n,threshold=r["threshold"],
                                OFF=r["off"],ON100=r["on"],delta=r["delta"],delta_ci=r["ci"],
                                auc_OFF=r["conditions"]["OFF"]["auc"],auc_ON100=r["conditions"]["ON100"]["auc"],
                                calibration=r["calibration_n"],fp=r["fp"],human_test=r["human_n"],fpr=r["fpr"],
                                fpr_ci=r["fpr_ci"],exposure=r["exposure"],baseline=r["baseline"]))
    path=REPORT/"实验结果.md"
    s=path.read_text().split("\n",1)[1]
    pre,section=s.split("## 3. 部署型检测",1)
    after=section.split("## 4.",1)[1]
    path.write_text(gate_header(m)+"\n"+pre+"## 3. 部署型检测\n\n"+table("deployment_W150_stage1",records)+"\n\n## 4."+after)


if __name__=="__main__":
    main()
    (RUN/"scoring-stage-1.done").write_text(datetime.now().astimezone().isoformat()+"\n")
    while not (RUN/"stage-1-mac-verified").exists():
        time.sleep(5)
