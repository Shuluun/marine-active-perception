"""Draw the paired outcome decomposition using the two score summaries."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from score import read, D
import matplotlib.patches as patches

NAVY = "#18384B"
DARK = "#476476"
TEAL = "#007366"
RUST = "#B85124"
FAINT = "#E1EBF0"
plt.rcParams.update({"font.family":"DejaVu Sans", "text.color":NAVY})
fig = plt.figure(figsize=(12,7.7), facecolor="white")
ax = fig.add_axes([0,0,1,1])
ax.set_xlim(0,1)
ax.set_ylim(0,1)
ax.axis('off')

def text(x,y,s,size=10,bold=False,ha="left",color=NAVY):
    ax.text(x,y,s,fontsize=size,weight="bold" if bold else "normal",
            va="center",ha=ha,color=color)

def bar(x,y,w,h,c):
    ax.add_patch(patches.Rectangle((x,y-h/2),w,h,fc=c,ec='none'))

def panel(y,title,data,n,labels):
    text(.035,y,title,12,True)
    text(.87,y,"Correct",9.5,True,"center",DARK)
    text(.87,y-.024,"Original  →  Florida",9,False,"center",DARK)
    for j,(r,label) in enumerate(zip(data,labels)):
        base,adapt,gain,loss = [int(r[k]) for k in ('frozen','adapted','gained','lost')]
        both = base-loss
        neither = n-both-gain-loss
        assert n==int(r.get("n",r.get("targets"))) and both==adapt-gain
        assert min(both,gain,loss,neither)>=0
        v = y-.064-j*.066
        text(.035,v,label,10)
        # Segments sort outcomes within the row. No item alignment across rows.
        span = .48
        pos = .275
        for count,color in ((both,NAVY),(gain,TEAL),(loss,RUST),(neither,FAINT)):
            if count>0:
                w = span*count/n
                bar(pos,v,w,.041,color)
                if w>.008:
                    text(pos+w/2,v,str(count),8 if w<.018 else 9,True,"center","white" if color!=FAINT else DARK)
                pos += w
        text(.87,v,f"{base}/{n}  →  {adapt}/{n}",11,True,"center")

text(.035,.952,"Florida prototypes trade off gains and losses",20,True)
text(.035,.903,"The same images or tracks are paired across classifiers. Each bar covers all targets in that panel.",11,color=DARK)
for x,c,t in [(.035,NAVY,"Correct under both"),(.295,TEAL,"Gained"),(.469,RUST,"Lost"),(.602,FAINT,"Incorrect or missed under both")]:
    bar(x,.843,.017,.024,c)
    text(x+.026,.843,t,10)
abc = [r for r in read('summary.csv') if r['group']=='all']
assert [(r['view'], r['classes']) for r in abc]==[('image','3'),('image','7'),('proposal','3'),('proposal','7')]
panel(.766,"A    ABC islands   /   54 held-out observations",[abc[i] for i in [0,2,1,3]],54,
      ["Image  ·  3 options","Top box  ·  3 options","Image  ·  7 options","Top box  ·  7 options"])
bar(.035,.455,.923,.0015,FAINT)
gulf=read('gulf_summary.csv')
assert [(r['source'], r['classes']) for r in gulf]==[('reference','3'),('reference','7'),('pooled2','7'),('nested10','7')]
panel(.409,"B    Gulf of Mexico   /   10 previously examined identities",gulf,10,
      ["True boxes  ·  3 options","True boxes  ·  7 options","28 tracks  ·  7 options","176 tracks  ·  7 options"])
text(.035,.078,"Only three species have reference labels. Panel A checks observation-level labels. Panel B reuses the old survey clips.",9.8,color=DARK)
text(.035,.042,"Seven options retain the four other original probabilities. A missing track counts as a miss. Counts within bars are paired outcomes.",9.8,color=DARK)
fig.savefig(D/'transfer.png',dpi=160,facecolor='white')
