"""Draws the compact two-row architecture diagram used in the README and report.

Run from the repository root: python docs/make_architecture_compact.py
"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
LLM="#dbe8f8"; PY="#e6e5e0"; INK="#3a3936"; EDGE="#52514e"
fig,ax=plt.subplots(figsize=(11,3.6)); ax.set_xlim(-0.1,11); ax.set_ylim(0,3.6); ax.axis('off')
W,H=1.3,0.7
def box(x,y,t,c,oval=False):
    if oval:
        from matplotlib.patches import Ellipse
        ax.add_patch(Ellipse((x,y),1.05,0.55,fc="white",ec=EDGE,lw=1.2))
    else:
        ax.add_patch(FancyBboxPatch((x-W/2,y-H/2),W,H,boxstyle="round,pad=0.02,rounding_size=0.1",fc=c,ec=EDGE,lw=1.2))
    ax.text(x,y,t,ha='center',va='center',fontsize=13,color="#1f1e1c")
def arr(x1,y1,x2,y2,ls='-',lab=None,lx=None,ly=None,ha='center'):
    ax.annotate('',xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle='-|>',color=EDGE,lw=1.2,ls=ls,mutation_scale=12))
    if lab: ax.text(lx if lx is not None else (x1+x2)/2, ly if ly is not None else (y1+y2)/2+0.12, lab, ha=ha,va='bottom',fontsize=11.5,color=INK)
y1,y2=2.0,0.55
xs=[0.5,2.0,4.3,6.6,8.9]
box(xs[0],y1,"START",None,True)
box(xs[1],y1,"Game\nDesigner",LLM)
box(xs[2],y1,"Rules\nLawyer",LLM)
box(xs[3],y1,"Simulator\n(Python)",PY)
box(xs[4],y1,"Balance\nAnalyst",LLM)
box(8.9,y2,"Fun\nCritic",LLM)
box(6.6,y2,"Finalize\n(Python)",PY)
box(4.3,y2,"Rulebook\nWriter",LLM)
box(2.0,y2,"END",None,True)
arr(xs[0]+0.53,y1,xs[1]-W/2,y1)
arr(xs[1]+W/2,y1,xs[2]-W/2,y1,lab="RuleSet")
arr(xs[2]+W/2,y1,xs[3]-W/2,y1,'--',"valid")
arr(xs[3]+W/2,y1,xs[4]-W/2,y1,'--',"ok")
arr(8.9,y1-H/2,8.9,y2+H/2,'--',"balanced",lx=8.98,ly=1.2,ha='left')
arr(8.9-W/2,y2,6.6+W/2,y2,'--',"fun ≥ min")
arr(6.6-W/2,y2,4.3+W/2,y2,'--',"best valid")
arr(4.3-W/2,y2,2.0+0.53,y2)
# feedback bus
bus=3.25
ax.plot([2.0,2.0],[bus,y1+H/2+0.02],color=EDGE,lw=1.2,ls='--')
ax.annotate('',xy=(2.0,y1+H/2),xytext=(2.0,y1+H/2+0.25),arrowprops=dict(arrowstyle='-|>',color=EDGE,lw=1.2,mutation_scale=12))
ax.plot([2.0,10.2],[bus,bus],color=EDGE,lw=1.2,ls='--')
for x,lab in [(4.3,"invalid"),(6.6,"engine error"),(8.9,"unbalanced")]:
    ax.plot([x,x],[y1+H/2,bus],color=EDGE,lw=1.2,ls='--'); ax.text(x-0.07,bus-0.3,lab,fontsize=11.5,color=INK,ha='right')
ax.plot([8.9+W/2,10.2,10.2],[y2,y2,bus],color=EDGE,lw=1.2,ls='--'); ax.text(10.27,1.35,"fun < min",fontsize=11.5,color=INK,rotation=90,va='center')
ax.text(2.07,bus+0.07,"revise: feedback returns to the Designer",fontsize=11.5,color=INK)
ax.text(5.45,y2-H/2-0.13,"Any agent routes to Finalize once the iteration budget is used",ha='center',va='top',fontsize=12,color=INK,style='italic')
plt.savefig('docs/langgraph_architecture_compact.png',dpi=200,bbox_inches='tight',pad_inches=0.05)
