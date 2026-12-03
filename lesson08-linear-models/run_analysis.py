"""Reproduce the submitted worksheet using the bundled data/heart.csv."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']: os.environ[k]='1'
from pathlib import Path
import json, hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.naive_bayes import GaussianNB
from sklearn.dummy import DummyClassifier
from sklearn.base import clone
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss, confusion_matrix, roc_curve
from sklearn.calibration import calibration_curve
from threadpoolctl import threadpool_limits
threadpool_limits(1)
ROOT=Path(__file__).resolve().parent; OUT=ROOT/'results'; OUT.mkdir(exist_ok=True)
FIG=OUT/'figures'; FIG.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':180})
df=pd.read_csv(ROOT/'data'/'heart.csv');target='heart_disease_present'
num=['age','trestbps','chol','thalach','oldpeak'];cat=['sex','cp','fbs','restecg','exang','slope','ca','thal'];features=num+cat
dev_idx,test_idx=train_test_split(np.arange(len(df)),test_size=.2,stratify=df[target],random_state=2026)
X=df[features];y=df[target].astype(int);Xd=X.iloc[dev_idx];yd=y.iloc[dev_idx];Xt=X.iloc[test_idx];yt=y.iloc[test_idx]
pd.DataFrame({'sample_id':df.sample_id,'partition':np.where(np.isin(np.arange(len(df)),dev_idx),'development','test')}).to_csv(OUT/'split.csv',index=False)
def make_pre(extra=False,categories='auto'):
 steps=[('impute',SimpleImputer(strategy='median'))]
 # Skew stress is implemented separately below with fixed-unit exponential transform.
 steps.append(('scale',StandardScaler()))
 return ColumnTransformer([('num',Pipeline(steps),num+(['age_nearcopy'] if extra else [])),('cat',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('onehot',OneHotEncoder(drop='first',handle_unknown='ignore',sparse_output=False,categories=categories))]),cat)])
def pipe(model,extra=False,categories='auto'):return Pipeline([('pre',make_pre(extra,categories)),('model',model)])
models={'Baseline':pipe(DummyClassifier(strategy='prior')),'Gaussian NB':pipe(GaussianNB()),'LDA':pipe(LinearDiscriminantAnalysis(solver='svd')),'Logistic':pipe(LogisticRegression(C=1.0,solver='lbfgs',max_iter=5000))}
def metrics(yy,p,t=.5):
 tn,fp,fn,tp=confusion_matrix(yy,p>=t,labels=[0,1]).ravel()
 return {'AUC':roc_auc_score(yy,p),'AP':average_precision_score(yy,p),'Brier':brier_score_loss(yy,p),'LogLoss':log_loss(yy,p,labels=[0,1]),'Accuracy':(tp+tn)/len(yy),'Sensitivity':tp/(tp+fn),'Specificity':tn/(tn+fp),'Precision':tp/(tp+fp) if tp+fp else np.nan,'F1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else np.nan,'TN':int(tn),'FP':int(fp),'FN':int(fn),'TP':int(tp),'Cost':int(5*fn+fp),'threshold':float(t)}
folds=list(RepeatedStratifiedKFold(n_splits=5,n_repeats=5,random_state=2026).split(Xd,yd))
rows=[];oof={n:np.zeros(len(Xd)) for n in models};counts=np.zeros(len(Xd))
for k,(tr,va) in enumerate(folds):
 counts[va]+=1
 for name,base in models.items():
  m=clone(base).fit(Xd.iloc[tr],yd.iloc[tr]);p=m.predict_proba(Xd.iloc[va])[:,1]
  rows.append({'model':name,'fold':k+1,**metrics(yd.iloc[va],p)})
  oof[name][va]+=p
for n in oof:oof[n]/=counts
cv=pd.DataFrame(rows);cv.to_csv(OUT/'cv_folds.csv',index=False)
summary=cv.groupby('model')[['AUC','AP','Brier','LogLoss','Sensitivity','Specificity','Cost']].agg(['mean','std']);summary.to_csv(OUT/'cv_summary.csv')
pd.DataFrame([{'model':n,**metrics(yd,oof[n])} for n in models]).to_csv(OUT/'oof_metrics.csv',index=False)
pd.DataFrame({'sample_id':df.iloc[dev_idx].sample_id.values,'y':yd.values,**oof}).to_csv(OUT/'oof_predictions.csv',index=False)
print('CV finished',flush=True)
# Logistic is the prespecified primary candidate: conditional probability goal and mixed predictors.
thresholds=pd.DataFrame([metrics(yd,oof['Logistic'],t) for t in np.round(np.arange(.05,.951,.01),2)])
thresholds['distance_to_half']=abs(thresholds.threshold-.5)
chosen=float(thresholds.sort_values(['Cost','distance_to_half','threshold']).iloc[0].threshold)
thresholds.to_csv(OUT/'thresholds.csv',index=False)
model=clone(models['Logistic']).fit(Xd,yd);pre=model.named_steps['pre'];names=pre.get_feature_names_out();q=len(names)
categories=pre.named_transformers_['cat'].named_steps['onehot'].categories_
coef=model.named_steps['model'].coef_[0]
frozen={'dataset_sha256':hashlib.sha256((ROOT/'data'/'heart.csv').read_bytes()).hexdigest(),'seed':2026,'split':'216 development / 54 test; stratified','features':features,'continuous':num,'categorical':cat,'missing':'median continuous; most frequent categorical within training folds','encoding':'drop first, dense, unknown ignored; reference is smallest category','models':['prior baseline','GaussianNB','LDA svd','Logistic L2 C=1 max_iter=5000'],'primary':'Logistic prespecified for mixed-input conditional-probability task','cv':'5 folds x 5 repeats; average 5 held-out probabilities per development record','threshold_grid':'0.05:0.01:0.95','threshold_rule':'min 5FN+FP; then closest 0.5; then lower','threshold':chosen,'test_rule':'one primary evaluation after saving this file; no tuning on test','provenance':'reproduction with protocol checkpoint, not instructor-verified prospective blind study'}
(OUT/'frozen_protocol.json').write_text(json.dumps(frozen,ensure_ascii=False,indent=2),encoding='utf-8')
# Exploratory coefficient bootstrap, stable category definitions from development, refit imputation/scaling.
rng=np.random.default_rng(2026);Xdup=Xd.copy();Xdup['age_nearcopy']=Xd.age.values+rng.normal(0,.1,len(Xd))
base_boot=pipe(LogisticRegression(C=1.0,max_iter=5000),categories=categories)
dup_boot=pipe(LogisticRegression(C=1.0,max_iter=5000),extra=True,categories=categories)
boots=[];dupboots=[]
for b in range(300):
 ix=rng.integers(0,len(Xd),len(Xd))
 bm=clone(base_boot).fit(Xd.iloc[ix],yd.iloc[ix]);boots.append(bm.named_steps['model'].coef_[0])
 dm=clone(dup_boot).fit(Xdup.iloc[ix],yd.iloc[ix]);dupboots.append(dm.named_steps['model'].coef_[0][:6])
boots=np.array(boots);dupboots=np.array(dupboots)
ct=pd.DataFrame({'feature':names,'beta':coef,'OR':np.exp(coef),'beta_low':np.quantile(boots,.025,axis=0),'beta_high':np.quantile(boots,.975,axis=0),'sign_stability':np.mean(np.sign(boots)==np.sign(coef),axis=0)})
ct['OR_low']=np.exp(ct.beta_low);ct['OR_high']=np.exp(ct.beta_high);ct.to_csv(OUT/'coefficients.csv',index=False)
pd.DataFrame(boots,columns=names).to_csv(OUT/'coefficient_bootstrap.csv',index=False)
pd.DataFrame({'original_age':boots[:,0],'duplicate_age':dupboots[:,0],'nearcopy':dupboots[:,5],'sum':dupboots[:,0]+dupboots[:,5]}).to_csv(OUT/'collinearity_bootstrap.csv',index=False)
dm=clone(dup_boot).fit(Xdup,yd);dup_coef=dm.named_steps['model'].coef_[0]
simplecv=StratifiedKFold(5,shuffle=True,random_state=2026)
p_orig=cross_val_predict(models['Logistic'],Xd,yd,cv=simplecv,method='predict_proba')[:,1]
p_dup=cross_val_predict(pipe(LogisticRegression(C=1,max_iter=5000),extra=True),Xdup,yd,cv=simplecv,method='predict_proba')[:,1]
stress=[{'scenario':'Logistic original (5-fold)',**metrics(yd,p_orig)},{'scenario':'Logistic age nearcopy (5-fold)',**metrics(yd,p_dup)}]
# Fixed monotonic exponential transform of selected continuous units, dev only; a synthetic stress, not clinical transformation advice.
Xs=Xd.copy()
for c,scale in [('age',20),('trestbps',50),('chol',100),('thalach',50),('oldpeak',2)]:Xs[c]=np.exp(Xs[c]/scale)
for name in ['Logistic','LDA']:
 for label,xx in [('original',Xd),('skewed',Xs)]:
  pp=cross_val_predict(models[name],xx,yd,cv=simplecv,method='predict_proba')[:,1];stress.append({'scenario':name+' '+label,**metrics(yd,pp)})
pd.DataFrame(stress).to_csv(OUT/'stress.csv',index=False)
imp=SimpleImputer(strategy='median').fit_transform(Xd[num]);scaled=StandardScaler().fit_transform(imp)
cov0=np.cov(scaled[yd.values==0],rowvar=False);cov1=np.cov(scaled[yd.values==1],rowvar=False)
covdiff=np.linalg.norm(cov1-cov0,'fro')/np.linalg.norm((cov1+cov0)/2,'fro')
skew=pd.DataFrame({'feature':num,'skew_y0':pd.DataFrame(imp[yd.values==0]).skew().values,'skew_y1':pd.DataFrame(imp[yd.values==1]).skew().values});skew.to_csv(OUT/'assumptions.csv',index=False)
audit=pd.DataFrame({'feature':features,'missing_total':X.isna().sum(),'missing_dev':Xd.isna().sum(),'missing_test':Xt.isna().sum()}).reset_index(drop=True);audit.to_csv(OUT/'missing.csv',index=False)
print('Bootstrap and stress finished; evaluating frozen test',flush=True)
p_test=model.predict_proba(Xt)[:,1];testrow=metrics(yt,p_test,chosen)
pd.DataFrame([{'model':'Frozen Logistic',**testrow}]).to_csv(OUT/'test_metrics.csv',index=False)
pd.DataFrame({'sample_id':df.iloc[test_idx].sample_id.values,'y':yt.values,'p':p_test,'pred':(p_test>=chosen).astype(int)}).to_csv(OUT/'test_predictions.csv',index=False)
rng=np.random.default_rng(2042);cirows=[]
for b in range(2000):
 ix=rng.integers(0,len(yt),len(yt))
 if len(np.unique(yt.iloc[ix]))<2:continue
 cirows.append(metrics(yt.iloc[ix],p_test[ix],chosen))
ci=pd.DataFrame(cirows)
ciout=pd.DataFrame([{'metric':k,'estimate':testrow[k],'low':ci[k].quantile(.025),'high':ci[k].quantile(.975)} for k in ['AUC','AP','Brier','LogLoss','Accuracy','Sensitivity','Specificity','Precision','F1','Cost']]);ciout.to_csv(OUT/'test_ci.csv',index=False)
R={'q':q,'category_levels':{c:list(map(float,a)) for c,a in zip(cat,categories)},'train_counts':yd.value_counts().to_dict(),'test_counts':yt.value_counts().to_dict(),'cv':{n:{k:float(cv.loc[cv.model==n,k].mean()) for k in ['AUC','AP','Brier','LogLoss','Sensitivity','Specificity']} for n in models},'selected_threshold':chosen,'oof_selected':metrics(yd,oof['Logistic'],chosen),'oof_half':metrics(yd,oof['Logistic'],.5),'test':testrow,'covariance_relative_difference':covdiff,'missing_total':int(X.isna().sum().sum()),'age_original_beta':float(coef[0]),'age_duplicate_beta':float(dup_coef[0]),'nearcopy_beta':float(dup_coef[5]),'bootstrap_age_sd':float(boots[:,0].std()),'bootstrap_duplicate_age_sd':float(dupboots[:,0].std()),'bootstrap_nearcopy_sd':float(dupboots[:,5].std()),'stress':stress,'continuous_scaling':dict(zip(num,pre.named_transformers_['num'].named_steps['scale'].scale_.tolist())),'intercept':float(model.named_steps['model'].intercept_[0])}
(OUT/'results.json').write_text(json.dumps(R,ensure_ascii=False,indent=2),encoding='utf-8')
def save(n):plt.savefig(FIG/(n+'.png'),bbox_inches='tight');plt.savefig(FIG/(n+'.svg'),bbox_inches='tight');plt.close()
fig,ax=plt.subplots(figsize=(11,4));ax.axis('off')
items=[(.16,.78,'270 records\n120 positive / 150 negative'),(.50,.78,'Development: 216\n5-fold CV x 5 repeats'),(.84,.78,'Reserved test: 54\n24 positive / 30 negative'),(.50,.23,'Fold-only preprocessing\nL2 logistic; cost = 5 FN + FP'),(.84,.23,f'Freeze threshold: {chosen:.2f}\nOne final test evaluation')]
for x0,y0,txt in items:ax.text(x0,y0,txt,transform=ax.transAxes,fontsize=9,bbox=dict(boxstyle='round,pad=.6',fc='#eaf1f7',ec='#426780'),va='center',ha='center')
for start,end in [((.29,.78),(.37,.78)),((.64,.78),(.71,.78)),((.50,.64),(.50,.38)),((.65,.23),(.71,.23)),((.84,.64),(.84,.38))]:ax.annotate('',xy=end,xytext=start,xycoords='axes fraction',arrowprops={'arrowstyle':'->','color':'#426780'})
save('fig1_design')
fig,axs=plt.subplots(1,3,figsize=(11,3.6))
for ax,k in zip(axs,['AUC','Brier','LogLoss']):
 ns=list(models);means=[cv.loc[cv.model==n,k].mean() for n in ns];sd=[cv.loc[cv.model==n,k].std() for n in ns]
 ax.bar(range(4),means,yerr=sd,color=['#9b9b9b','#91adbe','#577d9c','#234e70'],capsize=3);ax.set_xticks(range(4),['Prior','GNB','LDA','Logistic'],rotation=20);ax.set_ylabel(k);ax.set_title('Mean +/- fold SD')
fig.tight_layout();save('fig2_cv')
fig,axs=plt.subplots(1,2,figsize=(10,3.5));axs[0].plot(thresholds.threshold,thresholds.Cost);axs[0].axvline(chosen,ls='--',color='red',label=f'Selected {chosen:.2f}');axs[0].legend();axs[0].set(xlabel='Threshold',ylabel='5 FN + FP (development OOF)')
axs[1].plot(thresholds.threshold,thresholds.Sensitivity,label='Sensitivity');axs[1].plot(thresholds.threshold,thresholds.Specificity,label='Specificity');axs[1].legend();axs[1].set(xlabel='Threshold',ylabel='Proportion');fig.tight_layout();save('fig3_threshold')
top=ct.assign(size=abs(ct.beta)).nlargest(10,'size').sort_values('beta')
fig,ax=plt.subplots(figsize=(9,5));ax.hlines(np.arange(len(top)),top.OR_low,top.OR_high,color='#426780');ax.scatter(top.OR,np.arange(len(top)),color='#234e70');ax.set_yticks(np.arange(len(top)),top.feature.str.replace('cat__','').str.replace('num__',''));ax.axvline(1,color='gray',ls='--');ax.set_xscale('log');ax.set_xlabel('Odds ratio; bootstrap percentile interval (300 resamples)');fig.tight_layout();save('fig4_or')
fig,axs=plt.subplots(1,2,figsize=(10,4));axs[0].boxplot([boots[:,0],dupboots[:,0],dupboots[:,5],dupboots[:,0]+dupboots[:,5]],tick_labels=['Original age','Age + copy','Copy','Sum'],showfliers=False);axs[0].tick_params(axis='x',rotation=20);axs[0].set_ylabel('Standardized coefficient (L2 logistic)')
ss=pd.DataFrame(stress).iloc[2:];axs[1].bar(range(4),ss.AUC,color=['#426780','#abc2d2','#426780','#abc2d2']);axs[1].set_xticks(range(4),['Logit\noriginal','Logit\nskewed','LDA\noriginal','LDA\nskewed']);axs[1].set_ylabel('Development 5-fold OOF AUC');fig.tight_layout();save('fig5_stress')
fig,axs=plt.subplots(1,3,figsize=(12,3.5));fpr,tpr,_=roc_curve(yt,p_test);axs[0].plot(fpr,tpr,label=f'AUC={testrow["AUC"]:.3f}');axs[0].plot([0,1],[0,1],ls='--',c='gray');axs[0].legend();axs[0].set(xlabel='False positive rate',ylabel='True positive rate')
frac,mean=calibration_curve(yt,p_test,n_bins=5,strategy='uniform');axs[1].plot(mean,frac,'o-');axs[1].plot([0,1],[0,1],ls='--',c='gray');axs[1].set(xlabel='Mean predicted probability',ylabel='Observed positive proportion',xlim=(0,1),ylim=(0,1))
cm=confusion_matrix(yt,p_test>=chosen);axs[2].imshow(cm,cmap='Blues');axs[2].set(xticks=[0,1],yticks=[0,1],xlabel='Predicted',ylabel='True',title=f'Threshold {chosen:.2f}')
for i in range(2):
 for j in range(2):axs[2].text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=18,color='white' if cm[i,j]>cm.max()/2 else 'black')
fig.tight_layout();save('fig6_test')
print(json.dumps(R,ensure_ascii=False,indent=2),flush=True)
