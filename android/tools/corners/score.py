"""Compare each run against generated truth, counting misses as zero."""
import csv, json, sys
import numpy as np
import cv2 as cv
from collections import defaultdict

truth = json.load(open(sys.argv[1]))
for path in sys.argv[2:]:
    scores = defaultdict(list)
    times = []
    for row in csv.DictReader(open(path)):
        name = row['id']
        q = np.array(truth[name],np.float32)
        p = np.fromstring(row['corners'],sep=' ',dtype=np.float32).reshape(-1,2)
        times.append(float(row['ms']))
        if not len(q):
            scores['negative'].append(int(not len(p)))
            continue
        iou = 0
        if len(p):
            inter = cv.intersectConvexConvex(p,q)[0]
            iou = inter/(cv.contourArea(p)+cv.contourArea(q)-inter)
        scores[name.split('_')[0]].append(iou)
        scores['all'].append(iou)
    assert len(times)==len(truth)
    print(path,'p50/p95 ms', np.percentile(times,[50,95]))
    for name,v in scores.items():
        print(name, sum(x>=.9 for x in v),len(v),round(np.mean(v),3))
