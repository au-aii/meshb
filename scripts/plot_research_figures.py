"""Reproducible diagrams and regression/constraint diagnostics for the research slides."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
from scripts.direct_surrogate3d import verify_saved_comparison

CAP=.154
METHODS={'ridge_1':'直接予測・線形','mlp_0.01_0':'直接予測・MLP','improved_0':'meshb＋FEM'}
MARKERS=['o','s','^']


def confusion(truth,pred,cap=CAP):
    t,p=np.asarray(truth)>cap,np.asarray(pred)>cap
    tp,fn,fp,tn=(int(np.sum(mask)) for mask in (t&p,t&~p,~t&p,~t&~p))
    ratio=lambda a,b:float(a/b) if b else None
    return dict(matrix=[[tp,fn],[fp,tn]],tp=tp,fn=fn,fp=fp,tn=tn,
        precision=ratio(tp,tp+fp),recall=ratio(tp,tp+fn),f1=ratio(2*tp,2*tp+fp+fn),
        false_omission=ratio(fn,fn+tn),support_positive=int(t.sum()),support_negative=int((~t).sum()))


def save(fig,out,name):
    fig.savefig(out/(name+'.png'),dpi=190,bbox_inches='tight',facecolor='white')
    fig.savefig(out/(name+'.svg'),bbox_inches='tight',facecolor='white')
    plt.close(fig)


def diagram(out):
    fig,ax=plt.subplots(figsize=(13,5.4));ax.set_xlim(0,13);ax.set_ylim(0,5.4);ax.axis('off')
    def box(x,y,w,h,text,grey='.96'):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.06,rounding_size=0.07',fc=grey,ec='.2',lw=1.1))
        ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=12)
    def arrow(x,y,xx,yy):ax.add_patch(FancyArrowPatch((x,y),(xx,yy),arrowstyle='-|>',mutation_scale=12,color='.2',lw=1.1))
    ax.text(.05,5.05,'学習時：計算して、良かった配分を教師にする',fontsize=15,weight='bold')
    box(.1,3.7,2.1,.8,'訓練用の形状・荷重\n10形状 × 2荷重')
    box(2.8,3.7,2.3,.8,'AMRと12候補\nFEMで各候補を採点')
    box(5.7,3.7,2.3,.8,'採点で改善した\n相対サイズ場（教師）')
    box(8.7,3.7,3.8,.8,'テンプレートの混ぜ方を学習\nmeshb：24係数＋20教師場')
    for a,b in [(2.2,2.8),(5.1,5.7),(8,8.7)]:arrow(a,4.1,b,4.1)
    ax.text(.05,2.95,'利用時：同じ入力から、二つの経路を比較する',fontsize=15,weight='bold')
    box(.1,1.1,2.1,1.0,'未知の形状・荷重\n穴の位置・半径6値\n荷重角度2値')
    box(2.9,1.95,2.4,.7,'meshbの予測サイズ場')
    box(6.1,1.95,2.2,.7,'メッシュ生成 → FEM')
    box(9.1,1.95,3.4,.7,'応力・変位・エネルギー')
    arrow(2.2,1.8,2.9,2.3);arrow(5.3,2.3,6.1,2.3);arrow(8.3,2.3,9.1,2.3)
    box(2.9,.65,2.4,.7,'直接予測：線形／MLP')
    box(6.1,.65,2.2,.7,'5個の応答値を予測')
    box(9.1,.65,3.4,.7,'同じ独立参照で誤差を比較')
    arrow(2.2,1.4,2.9,1.0);arrow(5.3,1,6.1,1);arrow(8.3,1,9.1,1)
    ax.text(.1,.36,'直接予測の教師：同じ20条件の高精度解析による5応答値。上段はmeshb側の教師作成。',fontsize=10,color='.3')
    ax.text(.1,.08,'固定：材料・拘束・荷重振幅。利用時の入力に対象問題のFEM解や参照解は渡さない。',fontsize=11,color='.3')
    save(fig,out,'architecture')


def produce(source,out):
    out.mkdir(parents=True,exist_ok=True)
    report=verify_saved_comparison(source);cases=report['cases'];keys=list(cases)
    truth=np.array([cases[k]['truth'] for k in keys]);pred={m:np.array([cases[k]['methods'][m]['prediction'] for k in keys]) for m in METHODS}
    err={m:np.array([cases[k]['methods'][m]['errors'] for k in keys]) for m in METHODS}
    plt.rcParams.update({'font.family':'Yu Gothic','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
    diagram(out)
    fig,axes=plt.subplots(1,3,figsize=(13,4.4))
    for j,title in enumerate(('最大応力','ひずみエネルギー','先端変位の大きさ')):
        ax=axes[j];x=truth[:,j] if j<2 else np.linalg.norm(truth[:,2:],axis=1)
        vals=[]
        for i,(m,label) in enumerate(METHODS.items()):
            y=pred[m][:,j] if j<2 else np.linalg.norm(pred[m][:,2:],axis=1);vals.extend(y)
            ax.scatter(x,y,label=label,marker=MARKERS[i],s=28,facecolors='none' if i!=2 else '.2',edgecolors=str(.1+i*.25),alpha=.8)
        low=min(x.min(),min(vals));high=max(x.max(),max(vals));pad=.04*(high-low)
        ax.plot([low-pad,high+pad],[low-pad,high+pad],color='.5',lw=1,ls='--');ax.set_xlim(low-pad,high+pad);ax.set_ylim(low-pad,high+pad)
        ax.set_title(title);ax.set_xlabel('独立参照');ax.set_ylabel('予測／FEMの値');ax.grid(alpha=.15)
        if j==1:ax.ticklabel_format(axis='both',style='sci',scilimits=(0,0))
    axes[0].legend(fontsize=8,frameon=False)
    fig.tight_layout();save(fig,out,'parity')
    fig,ax=plt.subplots(figsize=(10.5,4.4))
    for i,(m,label) in enumerate(METHODS.items()):
        ax.scatter(100*err[m][:,1],100*err[m][:,0],label=label,marker=MARKERS[i],s=33,facecolors='none' if i!=2 else '.2',edgecolors=str(.1+i*.25),alpha=.85)
    ax.set_xlabel('エネルギーの相対誤差（%）');ax.set_ylabel('最大応力の相対誤差（%）');ax.set_xlim(left=0);ax.set_ylim(bottom=0);ax.text(.98,.96,'左下ほど両方の誤差が小さい',transform=ax.transAxes,ha='right',va='top',fontsize=10);ax.legend(frameon=False);ax.grid(alpha=.15)
    fig.tight_layout();save(fig,out,'tradeoff')
    fig,axes=plt.subplots(1,3,figsize=(13,4.2))
    signed={m:100*(pred[m][:,0]/truth[:,0]-1) for m in METHODS}
    allvals=np.concatenate(list(signed.values()));bins=np.linspace(10*np.floor(allvals.min()/10),10*np.ceil(allvals.max()/10),17)
    for ax,(m,label) in zip(axes,METHODS.items()):
        ax.hist(signed[m],bins=bins,color='.75',edgecolor='white');ax.axvline(0,color='.2',lw=1);ax.axvline(-10,color='.2',lw=1,ls='--');ax.set_title(label);ax.set_xlabel('最大応力の符号付き誤差（%）');ax.set_ylabel('荷重条件数');ax.text(.04,.94,'負：応力を小さく予測',transform=ax.transAxes,va='top',fontsize=9);ax.grid(axis='y',alpha=.15)
    fig.tight_layout();save(fig,out,'signed_errors')
    diagnostics={m:confusion(truth[:,0],pred[m][:,0]) for m in METHODS}
    ambiguous=[]
    for key in keys:
        ref=json.loads((ROOT/'runs/holdout_f1/data'/key/'reference.json').read_text());a,b=(ref['solves'][str(level)]['peak'] for level in ref['ref_levels'])
        if (a>CAP)!=(b>CAP):ambiguous.append(dict(case=key,coarse_peak=a,fine_peak=b))
    fig,axes=plt.subplots(1,3,figsize=(13,4.8))
    for ax,(m,label) in zip(axes,METHODS.items()):
        d=diagnostics[m];matrix=np.array(d['matrix']);ax.imshow(matrix,cmap='Greys',vmin=0,vmax=48)
        for row in range(2):
            for col in range(2):
                tag=[['TP','FN'],['FP','TN']][row][col];ax.text(col,row,f'{tag} = {matrix[row,col]}',ha='center',va='center',fontsize=16,weight='bold',color='white' if matrix[row,col]>24 else 'black')
        ax.set_xticks([0,1],['上限超過と予測','上限内と予測'],fontsize=10);ax.set_yticks([0,1],['参照：上限超過','参照：上限内'],fontsize=10);ax.set_title(label,fontsize=12)
        percent=lambda v:'未定義' if v is None else f'{100*v:.1f}%'
        ax.set_xlabel(f"Precision {percent(d['precision'])}\nRecall {percent(d['recall'])} / F1 {percent(d['f1'])}",fontsize=10)
    fig.tight_layout();save(fig,out,'confusion')
    summary=dict(cap=CAP,positive='peak stress > cap',negative='peak stress <= cap',operating_seed=0,
        cohort='48 previously inspected load cases / 24 shapes; retrospective diagnostic',methods=diagnostics,
        reference_classification_ambiguous=ambiguous,source_sha256=hashlib.sha256((source/'results.json').read_bytes()).hexdigest(),
        seed_summary={label:{str(s):confusion(truth[:,0],np.array([cases[k]['methods'][f'{prefix}_{s}']['prediction'][0] for k in keys])) for s in range(3)}
            for label,prefix in [('meshb','improved'),('MLP','mlp_0.01')]})
    (out/'classification.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    rows=[]
    for m,label in [('direct_ridge','直接予測・線形'),('direct_mlp','直接予測・MLP'),('meshb','meshb＋FEM')]:
        r=report['summary']['all'][m];c=r['joint_pass_count_per_seed']['0.1'];rows.append([label,*[f'{v*100:.2f}%' for v in r['mean']],str(min(c)) if min(c)==max(c) else f'{min(c)}〜{max(c)}'])
    fig,ax=plt.subplots(figsize=(12.5,3.6));ax.axis('off')
    table=ax.table(cellText=rows,colLabels=['方法','応力誤差 ↓','エネルギー誤差 ↓','変位誤差 ↓','全部10%以内 / 48 ↑'],loc='center',cellLoc='center',colWidths=[.22,.17,.2,.17,.24]);table.auto_set_font_size(False);table.set_fontsize(13);table.scale(1,2.6)
    for (r,c),cell in table.get_celld().items():cell.set_edgecolor('.75');cell.set_facecolor('.92' if r==0 else 'white')
    save(fig,out,'comparison_table')
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--source',type=Path,default=ROOT/'runs/surrogate_s0_verified');parser.add_argument('--out',type=Path,default=ROOT/'runs/research_figures');a=parser.parse_args();print(json.dumps(produce(a.source,a.out),ensure_ascii=False,indent=2))
