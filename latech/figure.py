import re
from reproduce import HERE, load, require
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':9,'pdf.fonttype':42})
fig,axs=plt.subplots(1,2,figsize=(6.3,2.24),sharey=True,gridspec_kw={'width_ratios':[1.6,1]})
for i,(l,k,n,name,c) in enumerate([('de',64,20,'German','#165587'),('dk',21,8,'Danish','#ad4623')]):
 d=load(l,n).drop_duplicates('author_id')
 s=(HERE.parent/'results'/l/'canon_sweep_log.txt').read_text('utf8')
 pts=[(int(u),int(v),float(w)) for u,v,w in re.findall(r'n =\s*(\d+):\s*(\d+) canon authors, ROC-AUC ([\d.]+)',s)]
 require([u for u,v,w in pts] == list(range(1,25 if l=='de' else 9)), 'incomplete sweep')
 require(all((d.n_proxies>=u).sum()==v for u,v,w in pts), 'wrong author counts')
 require(pts[n-1][2]==max(w for u,v,w in pts), 'changed threshold')
 ax=axs[i];ax.plot([u for u,v,w in pts],[w for u,v,w in pts],'-o',color=c,lw=1.35,ms=3)
 ax.set(ylim=(.49,.74),xticks=[1,4,8,12,16,20,24] if not i else range(1,9),xlabel='Minimum number of indicators')
 ax.set_title(name,loc='left',fontweight='bold',fontsize=10,color=c)
 ax.grid(axis='y',color='.87',lw=.55);ax.spines[['top','right']].set_visible(False)
 ax.scatter(n,pts[n-1][2],s=39,facecolor='white',edgecolor=c,zorder=5)
 ax.axhline(.5,color='.45',ls='--',lw=.7)
axs[0].set_ylabel('Mean ROC-AUC')
fig.tight_layout(pad=.4)
fig.savefig(HERE / 'canon_thresholds.pdf')
