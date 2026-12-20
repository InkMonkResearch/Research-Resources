"""Reproduce every empirical illustration in the template.
Synthetic educational benchmark only; no real assets or observations.
Usage: python reproduce.py
"""
from pathlib import Path
import csv, json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve, brier_score_loss, accuracy_score, confusion_matrix
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn import __version__ as sklearn_version

ROOT = Path(__file__).resolve().parent
FIG = ROOT / 'figures'; DATA = ROOT / 'data'
FIG.mkdir(exist_ok=True); DATA.mkdir(exist_ok=True)
rng = np.random.default_rng(46); n = 900
names = ['Vibration','Load','Temperature','Runtime','Noise']
X = np.column_stack([rng.normal(0,1,n),rng.uniform(0,1,n),rng.normal(25,4,n),rng.uniform(0,200,n),rng.normal(0,1,n)])
z = -1.1 + 1.05*X[:,0] + 1.45*(X[:,1]-.5) + .10*(X[:,2]-25) + .007*(X[:,3]-100) + .65*X[:,0]*X[:,1] + .23*X[:,4]
p = 1/(1+np.exp(-z)); y = rng.binomial(1,p)
idx = np.arange(n)
tr,te = train_test_split(idx,test_size=.25,stratify=y,random_state=46)
with open(DATA/'synthetic_data.csv','w',newline='') as f:
    wr=csv.writer(f);wr.writerow(['case_id','vibration_index','load_ratio','temperature_C','runtime_hours','noise_index','simulated_condition','split'])
    test=set(te)
    for i in idx:wr.writerow([i+1,*[f'{v:.9g}' for v in X[i]],int(y[i]),'test' if i in test else 'train'])
# Prespecified fixed settings. No test-set tuning.
models = {'Logistic regression':make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=2000,random_state=46)), 'Random forest':RandomForestClassifier(n_estimators=250,max_depth=5,min_samples_leaf=8,random_state=46,n_jobs=1)}
colors = ['#1E608D','#E07B35']; dark = '#19334C'; gray='#60768B'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':dark,'axes.titlecolor':dark,'xtick.color':gray,'ytick.color':gray,'axes.edgecolor':'#C5CED4','figure.facecolor':'white','pdf.fonttype':42})
def save(fig,name):
    fig.savefig(FIG/(name+'.pdf'),bbox_inches='tight',pad_inches=.10)
    plt.close(fig)
# Workflow
fig,ax=plt.subplots(figsize=(7.1,1.8)); ax.set_xlim(0,10);ax.set_ylim(0,2);ax.axis('off')
steps=[('Simulation','900 cases'),('Stratify','75% / 25%'),('Development','5-fold CV'),('Final fit','Training only'),('Evaluation','Held-out test')]
for i,(a,b) in enumerate(steps):
    x=.10+i*2
    box=FancyBboxPatch((x,.47),1.72,1.01,boxstyle='round,pad=.05,rounding_size=.08',facecolor=['#EAF3F8','#EAF3F8','#EAF3F8','#EAF3F8','#FDF0E4'][i],edgecolor=colors[0] if i<4 else colors[1],linewidth=1.2)
    ax.add_patch(box);ax.text(x+.86,1.08,a,ha='center',va='center',fontsize=8.5,color=dark,fontweight='bold');ax.text(x+.86,.79,b,ha='center',va='center',fontsize=8,color=gray)
    if i<4:ax.add_patch(FancyArrowPatch((x+1.74,.98),(x+1.97,.98),arrowstyle='-|>',mutation_scale=11,color=gray))
save(fig,'workflow')
# Distributions
fig,axs=plt.subplots(1,2,figsize=(7,2.8)); 
for ax,col,lab in zip(axs,[0,2],['Vibration index','Temperature (°C)']):
    vals=[X[tr][y[tr]==v,col] for v in (0,1)]
    b=ax.boxplot(vals,tick_labels=['Condition 0','Condition 1'],patch_artist=True,widths=.55,showfliers=False,medianprops={'color':dark,'linewidth':1.5})
    for patch,c in zip(b['boxes'],colors):patch.set_facecolor(c);patch.set_alpha(.75);patch.set_edgecolor(c)
    ax.set_ylabel(lab);ax.grid(axis='y',alpha=.2);ax.set_title(lab+' by class',weight='bold')
fig.tight_layout();save(fig,'distributions')
cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=46)
results={}; probs={}
fig,axs=plt.subplots(1,2,figsize=(7,3.0))
for (name,model),color in zip(models.items(),colors):
    cvscores=cross_val_score(model,X[tr],y[tr],cv=cv,scoring='roc_auc',n_jobs=1)
    model.fit(X[tr],y[tr]); prob=model.predict_proba(X[te])[:,1]; probs[name]=prob
    pred=(prob>=.5).astype(int); auc=roc_auc_score(y[te],prob); ap=average_precision_score(y[te],prob)
    ci_rng=np.random.default_rng(100)
    boot=[]
    for _ in range(1000):
        s=ci_rng.integers(0,len(te),len(te))
        if len(np.unique(y[te][s]))==2:boot.append(roc_auc_score(y[te][s],prob[s]))
    ci=np.percentile(boot,[2.5,97.5])
    results[name]={'cv_mean':float(cvscores.mean()),'cv_sd':float(cvscores.std(ddof=1)),'folds':cvscores.tolist(),'auc':float(auc),'lo':float(ci[0]),'hi':float(ci[1]),'ap':float(ap),'brier':float(brier_score_loss(y[te],prob)),'acc':float(accuracy_score(y[te],pred)),'cm':confusion_matrix(y[te],pred).tolist()}
    fpr,tpr,_=roc_curve(y[te],prob); axs[0].plot(fpr,tpr,color=color,lw=2,label=f'{name}: {auc:.3f}')
    pr,re,_=precision_recall_curve(y[te],prob);axs[1].plot(re,pr,color=color,lw=2,label=f'{name}: {ap:.3f}')
axs[0].plot([0,1],[0,1],ls='--',color=gray,lw=1);axs[0].set(xlim=(0,1),ylim=(0,1.025),xlabel='False positive rate',ylabel='True positive rate',title='ROC curves')
axs[1].axhline(y[te].mean(),ls='--',color=gray,lw=1);axs[1].set(xlim=(0,1),ylim=(0,1.025),xlabel='Recall',ylabel='Precision',title='Precision–recall curves')
for ax in axs:ax.grid(alpha=.17);ax.legend(loc='lower right',fontsize=7,frameon=False)
fig.tight_layout();save(fig,'performance')
# Calibration
fig,axs=plt.subplots(1,2,figsize=(7,2.8))
for (name,prob),c in zip(probs.items(),colors):
    obs,mean=calibration_curve(y[te],prob,n_bins=5,strategy='quantile')
    axs[0].plot(mean,obs,'o-',color=c,lw=1.8,markersize=4,label=name)
    axs[1].hist(prob,bins=np.linspace(0,1,11),histtype='step',lw=1.8,color=c,label=name)
axs[0].plot([0,1],[0,1],'--',color=gray,lw=1);axs[0].set(xlim=(0,1),ylim=(0,1),xlabel='Mean predicted probability',ylabel='Observed fraction',title='Calibration (5 quantile bins)')
axs[1].set(xlim=(0,1),xlabel='Predicted probability',ylabel='Number of test cases',title='Prediction distribution')
for ax in axs:ax.grid(alpha=.16);ax.legend(fontsize=7,frameon=False)
fig.tight_layout();save(fig,'calibration')
# Permutation importance of RF, exploratory
pi=permutation_importance(models['Random forest'],X[te],y[te],n_repeats=25,random_state=46,scoring='roc_auc',n_jobs=1)
order=np.argsort(pi.importances_mean)
fig,ax=plt.subplots(figsize=(6.9,2.55));ax.barh(np.array(names)[order],pi.importances_mean[order],xerr=pi.importances_std[order],color=colors[0],alpha=.88,error_kw={'ecolor':dark,'capsize':3,'lw':1})
ax.axvline(0,color=gray,lw=1);ax.set_xlabel('Mean decrease in test ROC AUC');ax.set_title('Random forest permutation sensitivity',weight='bold');ax.grid(axis='x',alpha=.18);fig.tight_layout();save(fig,'importance')
data={'seed':46,'n':n,'train_n':len(tr),'test_n':len(te),'train_pos':int(y[tr].sum()),'test_pos':int(y[te].sum()),'total_pos':int(y.sum()),'results':results,'versions':{'python':sys.version.split()[0],'numpy':np.__version__,'sklearn':sklearn_version,'matplotlib':matplotlib.__version__},'importance':[{'feature':name,'mean':float(v),'sd':float(s)} for name,v,s in zip(names,pi.importances_mean,pi.importances_std)]}
(DATA/'results.json').write_text(json.dumps(data,indent=2))
with open(DATA/'descriptives.csv','w',newline='') as f:
    wr=csv.writer(f);wr.writerow(['feature','train_mean','train_sd','test_mean','test_sd'])
    for i,name in enumerate(names):wr.writerow([name,X[tr,i].mean(),X[tr,i].std(ddof=1),X[te,i].mean(),X[te,i].std(ddof=1)])
print(json.dumps(data,indent=2))
# Regenerate the LaTeX tables and numerical macros from the same calculation.
vals = {'TotalCases':len(y),'TrainingCases':len(tr),'TestCases':len(te),'TrainingPositive':int(y[tr].sum()),'TestPositive':int(y[te].sum()),'TotalPositive':int(y.sum()),'PositivePct':f'{100*y.mean():.1f}'}
for key,prefix in [('Logistic regression','LR'),('Random forest','RF')]:
    for k,suffix in [('cv_mean','CV'),('cv_sd','SD'),('auc','AUC'),('lo','Lo'),('hi','Hi'),('ap','AP'),('brier','Brier'),('acc','Acc')]:vals[prefix+suffix]=f'{results[key][k]:.3f}'
(ROOT/'values.tex').write_text('% Generated by reproduce.py\n'+'\n'.join('\\newcommand{\\'+k+'}{'+str(v)+'}' for k,v in vals.items())+'\n')
desc=[]
def fmt3(v):
    return '0.000' if abs(v)<0.0005 else f'{v:.3f}'
for i,name in enumerate(names):
    desc.append(f'{name} & {fmt3(X[tr,i].mean())} & {X[tr,i].std(ddof=1):.3f} & {fmt3(X[te,i].mean())} & {X[te,i].std(ddof=1):.3f} '+chr(92)*2)
(ROOT/'descriptives_rows.tex').write_text(chr(92)+'newcommand{'+chr(92)+'DescriptivesRows'+'}{%\n'+'\n'.join(desc)+'\n}\n')
cvrows=[]
for i in range(5):
    cvrows.append(f'{i+1} & {results["Logistic regression"]["folds"][i]:.3f} & {results["Random forest"]["folds"][i]:.3f} '+chr(92)*2)
(ROOT/'cv_rows.tex').write_text(chr(92)+'newcommand{'+chr(92)+'CVRows'+'}{%\n'+'\n'.join(cvrows)+'\n}\n')
crows=[]
for name,v in results.items():
    tn,fp=v['cm'][0];fn,tp=v['cm'][1]
    crows.append(f'{name} & {tn} & {fp} & {fn} & {tp} '+chr(92)*2)
(ROOT/'confusion_rows.tex').write_text(chr(92)+'newcommand{'+chr(92)+'ConfusionRows'+'}{%\n'+'\n'.join(crows)+'\n}\n')
