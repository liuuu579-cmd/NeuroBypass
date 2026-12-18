"""Plot the exact additive decomposition for the two predeclared policies and reference."""
import os,sys,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
plt.rcParams.update({'font.size':10,'font.family':'DejaVu Sans','axes.spines.top':False,
                     'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False})
def main(folder):
    fig,axes=plt.subplots(1,2,figsize=(10.3,3.85),sharey=True)
    fig.subplots_adjust(left=.13,right=.975,top=.78,bottom=.23,wspace=.13)
    colors=['#AC5224','#007F81','#1A2A47']
    for ax,name,title in zip(axes,['opt','llama'],['OPT-13B','Llama 2 13B']):
        rows=json.loads((folder/f'{name}_c4.json').read_text())['methods']
        ax.axvline(0,c='#939EAB',lw=1,zorder=0)
        for i,key in enumerate(['original','soft','gain']):
            z=rows[key]
            diff=(rows['fixed800']['value']-z['shuffle'])*1000
            match=z['matching']*1000
            net=(rows['fixed800']['value']-z['value'])*1000
            assert abs(diff+match-net)<1.e-8
            y=2-i
            ax.barh(y+.12,diff,color=colors[0],height=.17)
            ax.barh(y-.10,match,color=colors[1],height=.17)
            ax.scatter(net,y,marker='D',color=colors[2],s=35,zorder=4)
            ax.text(net,y+.26,f'{net:+.2f}',color=colors[2],fontsize=9,ha='center',weight='bold')
        ax.set_title(title,loc='left',weight='bold',color=colors[2],pad=10)
        ax.set_xlim(-21,11)
        ax.set_ylim(-.5,2.6)
        ax.set_xticks([-20,-15,-10,-5,0,5,10])
        ax.grid(axis='x',color='#DEE4E8',lw=.6)
        ax.tick_params(length=0,pad=5)
        ax.set_axisbelow(True)
        ax.set_yticks([2,1,0],['Consensus','Soft vote','Gain router'])
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    fig.legend(handles=[Patch(color=colors[0],label='Route frequency effect'),
                        Patch(color=colors[1],label='Input matching effect'),
                        Line2D([],[],linestyle='none',marker='D',color=colors[2],label='Net KL reduction vs. default')],
               loc='upper center',frameon=False,ncol=3,bbox_to_anchor=(.53,1.0))
    fig.text(.55,.045,'KL reduction relative to the fixed default (× 10⁻³)     ·     Positive favors routing',
             ha='center',color=colors[2],fontsize=10)
    with (folder/'decomposition.png').open('xb') as f:fig.savefig(f,format='png',dpi=210)
    plt.close(fig)
if __name__=='__main__':main(Path(sys.argv[1]))
