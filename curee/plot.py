"""Render the map and the rank of the two highest-scoring 2 m cells."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patch
import pandas as pd
import numpy as np
D=Path(__file__).resolve().parent
df=pd.read_csv(D/'primary_cells.csv')
assert np.array_equal(df.top001,df.top025) and (df.top001.sum()==7)
a,b=df.nlargest(2,'mean001').index
assert [b,a]==df.nlargest(2,'mean025').index.tolist()
navy='#18384B'
teal='#007366'
rust='#B85124'
pale='#D7E4E7'
mint='#8ACBBF'
gray='#4D6A78'
plt.rcParams.update({'font.family':'DejaVu Sans','text.color':navy,'axes.labelcolor':gray,
                     'xtick.color':gray,'ytick.color':gray,'font.size':12,'svg.fonttype':'none'})
fig=plt.figure(figsize=(10.4,4.2),facecolor='white')
fig.text(.045,.916,'Same seven priority cells',fontsize=15,weight='bold')
fig.text(.045,.845,'Seven of 63 cells highlighted',fontsize=12.5,color=gray)
fig.text(.50,.916,'Different first choice',fontsize=15,weight='bold')
fig.text(.50,.845,'Mean detections per record',fontsize=12.5,color=gray)
ax=fig.add_axes([.035,.122,.395,.665])
ax.set_aspect('equal')
ax.set_xlim(df.x.min()-1.1,df.x.max()+1.1)
ax.set_ylim(df.y.min()-1.1,df.y.max()+1.1)
ax.axis('off')
for i,t in df.iterrows():
    color=teal if i==a else rust if i==b else mint if t.top001>0 else pale
    ax.add_patch(patch.Rectangle((t.x-.97,t.y-.97),1.94,1.94,fc=color,ec='white',lw=.7))
    if i in (a,b):
        ax.text(t.x,t.y,'A' if i==a else 'B',color='white',ha='center',va='center',fontsize=12.5,weight='bold')
ax2=fig.add_axes([.50,.138,.46,.58])
ax2.set_xlim(-.38,1.36);ax2.set_ylim(.67,2.33);ax2.axis('off')
for y in (1,2):
    ax2.plot([0,1],[y,y],color=pale,lw=1.8,zorder=0)
    ax2.text(.5,y-.018,'1st' if y==2 else '2nd',ha='center',va='center',fontsize=11.5,color=gray,bbox=dict(facecolor='white',edgecolor='none',pad=2))
for i,label,y0,y1,color in [(a,'A',2,1,teal),(b,'B',1,2,rust)]:
    ax2.plot([0,1],[y0,y1],color=color,lw=3,marker='o',markersize=10,markeredgewidth=1.4,markeredgecolor='white')
    for x,y,col in [(0,y0,'mean001'),(1,y1,'mean025')]:
        ax2.text(x+(.07 if x else -.07),y,f'{label}  {df.loc[i,col]:.2f}',fontsize=12.3,weight='bold',ha='left' if x else 'right',va='center',color=color)
for x,t in [(0,'conf001'),(1,'conf025')]:
    ax2.text(x,2.29,t,fontsize=12.5,weight='bold',ha='center',va='center')
fig.text(.046,.034,'Each square spans 2 m × 2 m.',color=gray,fontsize=11.2)
fig.text(.50,.034,f'Cell A has {df.loc[a,"records"]} records and cell B has {df.loc[b,"records"]}.',color=gray,fontsize=11.2)
fig.savefig(D/'hotspots.png',dpi=210)

