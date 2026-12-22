"""AP 2026. Run from repository root with Python 3.9+ and numpy."""
import csv, json, os, tempfile, subprocess, concurrent.futures as cf
from collections import defaultdict
from datetime import datetime, timezone, timedelta
from zoneinfo import ZoneInfo
from pathlib import Path
import numpy as np

ROOT=Path.cwd()
output=ROOT/('v3/predictions.json' if os.getenv('AP_LOCAL') else 'predictions.json')
if not os.getenv('AP_LOCAL'):
    tmp=tempfile.TemporaryDirectory()
    os.chdir(tmp.name)
base='https://api.sleeper.app/'
league=base+'v1/league/1314307626137321472'
query='?season_type=regular'+''.join('&position[]='+p for p in 'QB RB WR TE K DEF DL LB DB'.split())
def fetch(pair):
    name,url=pair
    if not Path(name).exists():
        wx='open-meteo.com' in url
        subprocess.run(['curl','--fail','--retry','0' if wx else '2','--max-time','8' if wx else '45','-gsSL',url,'-o',name],check=True)
def run(tasks):
    with cf.ThreadPoolExecutor(5) as pool:list(pool.map(fetch,tasks))
def read(name):return json.loads(Path(name).read_text())
run([('league',league),('games.csv','https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv')])
sc=read('league')['scoring_settings']
old=base+'v1/league/'+read('league')['previous_league_id']
run([('oldleague',old)])
assert sc==read('oldleague')['scoring_settings']
games=defaultdict(dict)
for g in csv.DictReader(open('games.csv')):
    if g['game_type']!='REG' or g['season'] not in ['2023','2024','2025','2026'] or int(g['week'])>17:continue
    t=datetime.fromisoformat(g['gameday']+'T'+g['gametime']).replace(tzinfo=ZoneInfo('America/New_York')).astimezone(timezone.utc)
    for side,other in [('home','away'),('away','home')]:
        team,opp=[g[k+'_team'].replace('LA','LAR') if g[k+'_team']=='LA' else g[k+'_team'] for k in [side,other]]
        games[int(g['season']),int(g['week'])][team]=(t,opp,int(side=='home'),g)
now=datetime.now(timezone.utc)
def start(w):return min(v[0] for v in games[2026,w].values())
def final(w):return now>max(v[0] for v in games[2026,w].values())+timedelta(hours=9)
last=next((w for w in range(15,18) if not final(w)),17)
db=read(output) if output.exists() else {}
# Never regenerate a saved pre-kickoff forecast after kickoff.
db={w:d for w,d in db.items() if d.get('version') in (3,4)}
roots={2026:league,2025:old}
prev=read('oldleague')
for y in [2024,2023]:
    roots[y]=base+'v1/league/'+prev['previous_league_id']
    run([('lg'+str(y),roots[y])])
    prev=read('lg'+str(y))
tasks=[]
for year,end in [(2023,14),(2024,14),(2025,14),(2026,last)]:
    for w in range(1,end+1):
        if year<2026 or final(w):
            tasks.append((f's{year}-{w}',base+f'stats/nfl/{year}/{w}'+query))
        if w<5:continue
        tasks.append((('m' if year==2026 else 'old' if year==2025 else f'm{year}-')+str(w),roots[year]+'/matchups/'+str(w)))
        if year==2026 and (w<=14 and str(w) not in db or w>=15 and not final(w)):
            tasks.append((f'p2026-{w}',base+f'projections/nfl/2026/{w}'+query))
run(tasks)
coords=dict(BAL=(39.28,-76.62),NE=(42.09,-71.26),BUF=(42.77,-78.79),CAR=(35.23,-80.85),CHI=(41.86,-87.62),CIN=(39.10,-84.52),CLE=(41.51,-81.7),DEN=(39.74,-105.02),GB=(44.50,-88.06),JAX=(30.32,-81.64),KC=(39.05,-94.48),MIA=(25.96,-80.24),TEN=(36.17,-86.77),NYG=(40.81,-74.07),NYJ=(40.81,-74.07),PHI=(39.90,-75.17),PIT=(40.45,-80.02),SEA=(47.60,-122.33),SF=(37.40,-121.97),TB=(27.98,-82.50),WAS=(38.91,-76.86))
weather={}
if not final(last):
    for team,(t,opp,home,g) in games[2026,last].items():
        if not home or team not in coords or g['roof']!='outdoors':continue
        lat,lon=coords[team]
        try:
            fetch((team,f'https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&hourly=wind_speed_10m,precipitation,temperature_2m&wind_speed_unit=mph&temperature_unit=fahrenheit&forecast_days=10'))
            h=read(team)['hourly']
            i=h['time'].index(t.strftime('%Y-%m-%dT%H:00'))
            weather[team]=weather[opp]=[round(float(np.mean(h[k][i:i+3])),1) for k in ['wind_speed_10m','precipitation','temperature_2m']]
        except Exception as exc: print('Weather unavailable',team,exc)
run([(b,league+'/'+b) for b in ['winners_bracket','losers_bracket','rosters']])
rosters={r['roster_id']:r for r in read('rosters')}
def pts(stats):
    return round(sum(sc.get(k,0)*v for k,v in stats.items() if k in sc),2)
def position(x):
    pos=(x.get('player') or {}).get('position')
    return 'IDP' if pos in 'LB DL DB DE DT S FS SS CB NT ILB OLB EDGE'.split() else pos
def mean(a,default=0):return float(np.mean(a)) if len(a) else default
def rnd(a):return round(float(a),2)
def vector(pid,pos,team,schedule):
    t,opp,home,g=schedule.get(team,(None,None,0,{}))
    h=history[pid]
    ppg=mean([r[0] for r in h],priors[pos])
    form=mean([r[0] for r in h[-3:]],ppg)
    usage=np.mean(h[-4:],axis=0)[1:7] if h else np.zeros(6)
    margin=(mean(diff[team])-mean(diff[opp]))*.45+1.5*(2*home-1) if t else 0
    allowed=mean(defense[opp,pos],mean(pool[pos]))-mean(pool[pos])
    rate=mean(style[team],.56)
    v=[ppg,form,len(h)**.5,*usage,allowed,rate,margin,margin*usage[0],mean(pace[team],63),home]
    prev=prior[pid]
    anchor=(sum(r[0] for r in prev)+3*priors[pos])/(len(prev)+3)
    if h:
        a=np.array(h)
        usage4=a[-4:].mean(0)
        share=usage4[7]
        snaps=usage4[8]
        value=a[:,9].mean()
        air=usage4[10]
        recent=a[-2:,1:4].mean(0)
        early=a[:,1:4].mean(0)
        v.extend([anchor,share,snaps,value,air,*recent,*early,mean(scores_for[team],22),a[:,7].mean(),a[:,8].mean(),a[-1,8]])
    else:
        v.extend([anchor]+[0]*14)
        share=snaps=0
    return v,[rnd(ppg),rnd(form),rnd(allowed),rnd(rate*100),rnd(margin),len(h),rnd(usage[0]),rnd(usage[1]),rnd(100*share),rnd(100*snaps),rnd(anchor)]
def fit(samples,penalty=120):
    a=np.array(samples)
    X,y=a[:,:-1],a[:,-1]
    center=X.mean(0)
    scale=np.maximum(X.std(0),1e-5)
    z=(X-center)/scale
    beta=np.linalg.solve(np.dot(z.T,z)+penalty*np.eye(z.shape[1]),np.dot(z.T,y-y.mean()))
    return lambda v:float(y.mean()+np.dot((v-center)/scale,beta)), y-y.mean()-np.dot(z,beta)
priors=dict(QB=19,RB=10,WR=10,TE=8,K=8,IDP=8)
training=defaultdict(list)
legacy=defaultdict(list)
skill={"WR","TE","RB"}
from collections import Counter
import hashlib
rates=defaultdict(Counter)
components=defaultdict(list)
categories={
    'QB':'pass_att pass_cmp pass_yd pass_td pass_int pass_fd rush_att rush_yd rush_td rush_fd',
    'RB':'rush_att rush_yd rush_fd rush_td rec_tgt rec rec_yd rec_fd rec_td',
    'WR':'rec_tgt rec rec_yd rec_fd rec_td rush_att rush_yd rush_td rush_fd',
    'TE':'rec_tgt rec rec_yd rec_fd rec_td',
    'K':'fgm fgm_yds_over_30 fgmiss xpm xpmiss',
    'IDP':'idp_tkl idp_tkl_loss idp_sack idp_qb_hit idp_int idp_pass_def idp_ff idp_fum_rec'}
keys={p:v.split() for p,v in categories.items()}
slots=[k for k in read('league')['roster_positions'] if k!='BN']
assert len(slots)==13
unavailable={'Out','IR','PUP','Suspended','NFI','Inactive'}
def status(x):return (x.get('player') or {}).get('injury_status')
def features(v,team,schedule,pos):
    # Opponent quality adjusted for prior opponents' typical output.
    g=schedule[team][3]
    rest=float(g.get('home_rest' if schedule[team][2] else 'away_rest') or 7)
    margin=v[11]
    passes=np.clip(v[10]-.004*margin,.35,.8)*v[13]
    return v+[float(passes),float(v[13]-passes),min(14,rest),mean(quality[schedule[team][1],pos],0)]
def train_stats(rows):
    x,y=map(np.asarray,zip(*rows))
    m=x.mean(0);sd=np.maximum(x.std(0),.1)
    z=(x-m)/sd
    b=np.linalg.solve(np.dot(z.T,z)+150*np.eye(z.shape[1]),np.dot(z.T,y-y.mean(0)))
    return lambda v:y.mean(0)+np.dot((v-m)/sd,b)
def adjust(raw,j):
    patched=raw.copy()
    for stat,basekey in [('pass_fd','pass_cmp'),('rush_fd','rush_att'),('rec_fd','rec')]:
        ratio=min(1,rates[j][stat]/max(1,rates[j][basekey]))
        patched[stat]=raw.get(basekey,0)*ratio
    return pts(patched)
def workloads(projections):
    lost=Counter();active=Counter()
    for pid,x in projections.items():
        if not history.get(pid) or not x.get('team'):continue
        for k in (1,2):
            vol=mean([a[k] for a in history[pid][-4:]])
            key=x['team'],k
            if status(x) in unavailable:
                if pid in last_active[x['team']]:lost[key]+=vol
            else:active[key]+=vol
    return {key:min(.25,.55*vol/max(1,active[key])) for key,vol in lost.items()}
def statline(j,v,team,model,bonus):
    out=model(features(v,team,schedule,j))
    vals={k:max(0,float(x)) for k,x in zip(keys[j],out)}
    for k in vals:
        if j in skill:
            vals[k]*=1+bonus.get((team,1 if k.startswith('rush') else 2),0)
    for a,b in [('pass_cmp','pass_att'),('pass_fd','pass_cmp'),('rec','rec_tgt'),('rec_fd','rec'),('rush_fd','rush_att')]:
        if a in vals:vals[a]=min(vals[a],vals[b])
    return {k:rnd(v) for k,v in vals.items()},rnd(pts(vals)+float(out[-1]))
N=10000
P,R,T='pass_att','rush_att','rec_tgt'
def game(a,b):
    # Matching NFL offenses and opposing defenses. Shrink noisy season rates.
    def rate(rows,k,prior,n=4):
        return (prior*n+sum(x[k] for x in rows))/(len(rows)+n)
    def strength(team):
        return rate(off[team],'td',2.45)-rate(defense_v4[team],'td',2.45)
    rng=np.random.default_rng([2026,w,*map(ord,a+'-'+b)])
    margin=np.clip(5*(strength(a)-strength(b)),-14,14)
    # Shared pace and opposing game scripts on identical draws.
    swing=rng.normal(margin,13,N)
    tempo=rng.normal(0,5,N)
    for team,opp,lead in [(a,b,swing),(b,a,-swing)]:
        own,defense=off[team],defense_v4[opp]
        plays=.65*rate(own,'plays',60)+.35*rate(defense,'plays',60)
        share=.7*rate(own,'share',.56)+.3*rate(defense,'share',.56)
        volume=np.clip(plays+tempo+rng.normal(0,5,N),35,90).round().astype(int)
        passes=rng.binomial(volume,np.clip(share-.0045*lead,.28,.85))
        rush=volume-passes
        td=.65*rate(own,'td',2.45)+.35*rate(defense,'td',2.45)
        scores=rng.poisson(np.clip(td+.037*lead+.015*tempo,.25,6))
        pt=rng.binomial(scores,np.clip(.60+.8*(share-.56)-.003*lead,.28,.85))
        target_rate=(sum(x[T] for x in own)+95)/(sum(x[P] for x in own)+100)
        env[team]={P:passes.mean(),R:rush.mean(),T:passes.mean()*min(1,target_rate),
                   'pass_td':pt.mean(),'rush_td':(scores-pt).mean()}
def predict_v4(p):
    old=p.get('line')
    j=p['pos']
    if j not in ['QB','RB','WR','TE'] or not old or p.get('out') or p['ap']==None:return p['ap'],old
    team=p['team']
    h=role_history[p['id'],team][-6:]
    if len(h)<2 or not p['opp']:return p['ap'],old
    if team not in env:game(*sorted([team,p['opp']]))
    budget=env[team]
    new=old.copy()
    def share(k,prior,weight):
        num=prior*weight;den=weight
        for i,(s,total) in enumerate(reversed(h)):
            num+=s[k]*.72**i;den+=total[k]*.72**i
        return min(1,num/den)
    def role(k):
        prior=old.get(k,0)/max(1,budget[k])
        base=share(k,prior,30)
        recent=np.mean([s['off_snp']/max(s['tm_off_snp'],s['off_snp'],1) for s,_ in h[-2:]])
        avg=np.mean([s['off_snp']/max(s['tm_off_snp'],s['off_snp'],1) for s,_ in h])
        return min(1,base*np.clip(1+.5*(recent-avg),.8,1.2))
    # Adjust volume and its dependent outcomes together. Keep v3 efficiency.
    for k,related,rz,td in [(P,['pass_cmp','pass_yd','pass_int','pass_fd'],None,'pass_td'),
                            (R,['rush_yd','rush_fd'],'rush_rz_att','rush_td'),
                            (T,['rec','rec_yd','rec_fd'],'rec_rz_tgt','rec_td')]:
        if k not in old:continue
        frac=role(k)
        volume=budget[k]*frac
        scale=np.clip((volume+.5)/(old[k]+.5),.55,1.65)
        new[k]=volume
        for key in related:
            if key in old:new[key]=old[key]*scale
        if td in old:
            rzshare=share(rz,frac,12) if rz else frac
            new[td]=budget['pass_td' if k!=R else 'rush_td']*(.35*frac+.65*rzshare)
    for x,y in [('pass_cmp',P),('pass_fd','pass_cmp'),('rec',T),('rec_fd','rec'),('rush_fd',R)]:
        if x in new:new[x]=min(new[x],new[y])
    # v3 includes a direct points model. Retain its residual, weather and bonuses.
    blend={k:.55*v+.45*new[k] for k,v in old.items()}
    delta=sum(sc.get(k,0)*(blend[k]-old[k]) for k in old)
    return round(max(0,p['ap']+delta*(1-(p.get('cut') or 0)/100)),2),blend
def ingest(data):
    totals=defaultdict(Counter)
    opponents={}
    for pid,(team,opp,s) in data.items():
        if s.get('off_snp') or any(k in s for k in [P,T,R]):
            totals[team].update(s)
            opponents[team]=opp
    for team,x in totals.items():
        x['plays']=x[P]+x[R]
        x['share']=x[P]/max(1,x['plays'])
        x['td']=x['pass_td']+x['rush_td']
        off[team].append(x);defense_v4[opponents[team]].append(x)
    for pid,(team,opp,s) in data.items():
        if s.get('off_snp') or any(k in s for k in [P,T,R]):
            role_history[pid,team].append((Counter(s),totals[team]))

off,defense_v4,role_history=defaultdict(list),defaultdict(list),defaultdict(list)
def hybrid(p):
    if 'v4' in p or p.get('ap') is None:return
    old=p['ap']
    value,line=predict_v4(p)
    p['v3']=old
    p['v4']=value
    p['line']={k:rnd(v) for k,v in line.items()} if line else {}
    # Keep half-cent values until the displayed total is rounded.
    p['ap']=(value+p['adj'])/2 if p.get('adj') is not None else value
    for k in ['lo','hi']:
        if p.get(k) is not None:p[k]=rnd(p[k]+p['ap']-old)
    p.pop('mix',None)
def upgrade(entry):
    if entry.get('version')==4:return
    for u in entry['teams']:
        for p in u['players']+list(u.get('pool',{}).values()):hybrid(p)
        for mode in ('current','expected','optimal'):u.pop(mode+'Win',None)
    for p in entry.get('archive',{}).values():hybrid(p)
    # Old opening snapshots lack the underlying stat lines. Never invent them.
    if entry.get('initial'):entry['initial']['legacy']=True
    entry['reconstructed']=True
    entry['version']=4

def allowed(slot,p):
    return p in {'FLEX':skill,'SUPER_FLEX':skill|{'QB'},'IDP_FLEX':{'IDP'}}.get(slot,{slot})
def lineup(starters,roster,mode):
    # Fixed slots first, then FLEX and SUPER_FLEX (nested eligible sets).
    chosen=[None]*len(slots)
    for n,p in enumerate(starters):
        if p.get('locked') or (mode=='expected' and p['ap']!=None and not p.get('out')):
            chosen[n]=p
    used={p['id'] for p in chosen if p}
    options=sorted((p for p in roster if not p.get('locked') and not p.get('out') and p['ap']!=None and p.get('eligible')),key=lambda p:-p['ap'])
    for i in sorted(range(len(slots)),key=lambda i:{'FLEX':1,'SUPER_FLEX':2}.get(slots[i],0)):
        if chosen[i]:continue
        q=next((p for p in options if p['id'] not in used and allowed(slots[i],p['pos'])),None)
        if q:chosen[i]=q;used.add(q['id'])
    return [p or (starters[i] if starters[i]['id'] not in used else empty()) for i,p in enumerate(chosen)]
def empty():return dict(id='0',name='Open slot',pos=None,ap=None,sl=None,actual=None,reason='No starter')
def simulate(rows,modes=('current','expected','optimal')):
    import random
    factors={}
    def normal(label):
        if label not in factors:
            seed=int(hashlib.sha256(f'{year}-{w}-{label}'.encode()).hexdigest()[:12],16)
            factors[label]=np.random.default_rng(seed).standard_normal(10000)
        return factors[label]
    def sample(p):
        if not p.get('ap'):return np.zeros(10000)
        j=p['pos'];t=p['team']
        passing={'QB':.60,'WR':.47,'TE':.4,'RB':-.12}.get(j,0)
        offense=-.22 if j=='IDP' else .24
        game=.19
        z=game*normal(':'.join(sorted([t,p['opp']])))+offense*normal('off'+(p['opp'] if j=='IDP' else t))+passing*normal('pass'+t)
        z+=np.sqrt(1-game**2-offense**2-passing**2)*normal('player'+p['id'])
        residual=baseline[j][1] if j not in skill else models[j][1]
        # Preserve empirical marginal errors while coupling ranks within NFL games.
        idx=np.argsort(z)
        y=np.empty(len(z))
        y[idx]=p['ap']+np.quantile(residual,(np.arange(len(z))+.5)/len(z))
        return y
    draws={}
    for u in rows:
        for mode in modes:
            players=u['players'] if mode=='current' else [u['pool'][i] for i in u[mode]]
            if len(players)!=13 or any(p['ap']==None for p in players):continue
            for p in players:
                if p['id'] not in draws:draws[p['id']]=sample(p)
            u[mode+'Sim']=sum(draws[p['id']] for p in players)
    for u in rows:
        other=next((b for b in rows if u['pair'] and b['pair']==u['pair'] and b is not u),None)
        for mode in modes:
            k=mode+'Sim'
            if other and k in u and k in other:
                a=u[k];b=other[k]
                u[mode+'Win']=rnd(100*(np.mean(a>b)+.5*np.mean(a==b)))
    for u in rows:
        for mode in modes:u.pop(mode+'Sim',None)
for year,end in [(2023,14),(2024,14),(2025,14),(2026,last)]:
    offensive=defaultdict(list)
    quality=defaultdict(list)
    last_active=defaultdict(set)
    rates=defaultdict(Counter)
    prior=history if year>2023 else defaultdict(list)
    scores_for=defaultdict(list)
    history,defense,pool,diff,style,pace=[defaultdict(list) for _ in range(6)]
    meta={}
    for w in range(1,end+1):
        done=year<2026 or final(w)
        schedule=games[year,w]
        env={}
        if year==2026 and str(w) in db:upgrade(db[str(w)])
        matches=read(('m' if year==2026 else 'old' if year==2025 else f'm{year}-')+str(w)) if w>=5 else []
        if w>=5 and year==2026 and (w<=14 and str(w) not in db or w>=15 and not done):
            projections={x['player_id']:x for x in read(f'p2026-{w}')}
            assert len(projections)>500
            baseline={p:fit(legacy[p],80) for p in priors}
            models={p:fit(training[p]) for p in skill}
            stat_models={p:train_stats(components[p]) for p in priors}
            bonus=workloads(projections) if not done else {}
            stamp=datetime.now(timezone.utc)
            priorweek=db.get(str(w),{})
            saved={p['id']:p for u in priorweek.get('teams',[]) for p in u.get('pool',{}).values() if p['id']!='0'}
            saved={**priorweek.get("archive",{}),**saved}
            teams=[]
            for r in matches:
                rid=r['roster_id']
                pair=r['matchup_id'] if w<=14 else next((b+str(m['m']) for b in ['winners_bracket','losers_bracket'] for m in read(b) if m['r']==w-14 and m.get('t1') and m.get('t2') and rid in (m['t1'],m['t2'])),None)
                bye=not pair and w==15 and any(m['r']==2 and rid in (m.get('t1'),m.get('t2')) for b in ['winners_bracket','losers_bracket'] for m in read(b))
                poolrows={'0':empty()}
                roster=rosters.get(rid,{})
                excluded=set((roster.get('taxi') or [])+(roster.get('reserve') or []))
                starterids=r['starters']
                assert len(starterids)==13
                ids=list(dict.fromkeys(starterids+([] if done else (r['players'] or []))))
                for pid in ids:
                    if pid=='0':continue
                    x=projections.get(pid,{})
                    info=x.get('player') or meta.get(pid,{}).get('player') or {}
                    name=(info.get('first_name','')+' '+info.get('last_name','')).strip() or pid
                    pos=position(x) or position(meta.get(pid,{}))
                    team=x.get('team') or meta.get(pid,{}).get('team')
                    kick,opp=schedule.get(team,[None,None])[:2]
                    row=dict(id=pid,name=name,pos=pos,team=team,opp=opp,ap=None,sl=None,actual=None,eligible=pid not in excluded)
                    poolrows[pid]=row
                    if not done:
                        prev=saved.get(pid)
                        locked=prev and prev.get('kick') and datetime.fromisoformat(prev['kick'])<=stamp
                        if locked or (kick and kick<=stamp):
                            if prev and prev.get('asof') and prev.get('kick') and prev['asof']<prev['kick'] and (not kick or prev['asof']<kick.isoformat()):
                                poolrows[pid]=dict(prev,locked=True)
                            else:row.update(locked=True,reason='No pregame snapshot')
                            continue
                        row.update(asof=stamp.isoformat(),kick=kick.isoformat() if kick else None,status=status(x))
                    if pos not in priors or not opp:
                        row['reason']='No scheduled game or missing player data'
                        continue
                    v,detail=vector(pid,pos,team,schedule)
                    old_predict,residual=baseline[pos]
                    v1=old_predict(v[:15]) if history[pid] else priors[pos]
                    v2=v1
                    if pos in skill and history[pid]:
                        predict,residual=models[pos]
                        anchor=(detail[0]*detail[5]+3*detail[10])/(detail[5]+3)
                        v2=.6*predict(v)+.4*anchor
                    line,statpts=statline(pos,v,team,stat_models[pos],bonus)
                    ap=.5*v2+.5*statpts if history[pid] else v2
                    if not done and pid not in starterids and status(x) not in unavailable:
                        # Avoid projecting typical fantasy starter volume for deep reserves.
                        if not history[pid]:row['reason']='No prior appearances';continue
                        if pos=='QB' and (v[5]<10 or history[pid][-1][3]<8):row['reason']='No recent starting role';continue
                        if pos=='K' and pid not in last_active[team]:row['reason']='No recent kicking role';continue
                        if pos in skill|{'IDP'}:
                            ap=min(ap,max(0,1.3*max(v[0],v[1])+1.5))
                    wx=weather.get(team) if not done else None
                    cut=0
                    if wx and pos in ('QB','WR','TE','K'):cut=min(.12,max(0,wx[0]-12)*.006+max(0,wx[1]-.5)*.015)
                    out=not done and status(x) in unavailable
                    ap=0 if out else rnd(max(0,ap*(1-cut)))
                    raw=x.get('stats') or {}
                    feed=pts(raw) if any(k in sc and sc[k] for k in raw) or raw.get('gp') else None
                    adjusted=adjust(raw,pos) if feed!=None else None
                    if out:adjusted=0
                    lo,hi=np.percentile(residual,[10,90]) if ap else (0,0)
                    row.update(ap=ap,sl=feed,adj=adjusted,mix=rnd((ap+adjusted)/2) if adjusted!=None else None,
                               detail=detail,wx=wx,cut=rnd(100*cut),lo=rnd(ap+lo),hi=rnd(ap+hi),out=out,
                               v1=rnd(max(0,v1)),v2=rnd(max(0,v2)),line=line,stat=statpts)
                    if not done and pos in skill:row['boost']=[rnd(100*bonus.get((team,k),0)) for k in [1,2]]
                for player in poolrows.values():hybrid(player)
                starters=[poolrows[pid] for pid in starterids]
                u=dict(id=rid,pair=pair,bye=bye,players=starters,pool=poolrows)
                for mode in ('expected','optimal'):
                    u[mode]=starterids if done else [p['id'] for p in lineup(starters,poolrows.values(),mode)]
                teams.append(u)
            if not done:
                # Keep earlier projections even when a player is cut between games.
                archive={pid:p for pid,p in saved.items() if not any(pid in u['pool'] for u in teams)}
                for pid,p in priorweek.get('archive',{}).items():
                    if not any(pid in u['pool'] for u in teams):archive[pid]=p
            simulate(teams)
            for u in teams:
                if done:
                    for k in ['pool','expected','optimal','expectedWin','optimalWin']:u.pop(k,None)
            if not done:
                assert len(teams)==12 and sum(p['ap']!=None for t in teams for p in t['players'])>60
                assert all(datetime.now(timezone.utc)<t for t,_,_,_ in schedule.values() if t>stamp)
            entry=dict(version=4,stamp=None if done else stamp.isoformat(),kick=start(w).isoformat(),teams=teams,done=False)
            if not done and priorweek.get('reconstructed'):entry['reconstructed']=True
            if not done:
                entry['archive']=archive
                entry['initial']=priorweek.get('initial') or dict(stamp=entry['stamp'],teams=[dict(id=u['id'],pair=u['pair'],players=[{k:p.get(k) for k in ['id','ap','adj','sl','v4','actual','pos']} for p in u['players']]) for u in teams])
            db[str(w)]=entry
        if not done:continue
        stats={x['player_id']:x for x in read(f's{year}-{w}')}
        assert len(stats)>500
        if year==2026:
            ingest({pid:(x['team'],x.get('opponent'),x.get('stats') or {}) for pid,x in stats.items() if x.get('team')})
        if year==2026 and str(w) in db:
            entry=db[str(w)]
            if entry.get('reconstructed') and entry.get('done') and w>=5 and not any('currentWin' in u for u in entry['teams']):
                baseline={j:fit(legacy[j],80) for j in priors}
                models={j:fit(training[j]) for j in skill}
                simulate(entry['teams'],('current',))
            if w>=15 and not entry.get('done'):
                frozen={pid:p for u in entry['teams'] for pid,p in u['pool'].items() if pid!='0'}
                frozen={**entry.pop('archive',{}),**frozen}
                for u in entry['teams']:
                    r=next(m for m in matches if m['roster_id']==u['id'])
                    u['players']=[frozen.get(pid,dict(empty(),id=pid,reason='No saved projection')) for pid in r['starters']]
                    for p in u['players']:
                        p['locked']=True
                        if p['ap']!=None:assert p['asof']<p['kick']
                baseline={j:fit(legacy[j],80) for j in priors}
                models={j:fit(training[j]) for j in skill}
                for u in entry['teams']:
                    u['expected']=u['optimal']=[p['id'] for p in u['players']]
                    u['pool']={p['id']:p for p in u['players']}
                simulate(entry['teams'])
                for u in entry['teams']:
                    for k in ['pool','expected','optimal','expectedWin','optimalWin']:u.pop(k,None)
            for u in entry['teams']+entry.get('initial',{}).get('teams',[]):
                r=next(m for m in matches if m['roster_id']==u['id'])
                scores=dict(zip(r['starters'],r['starters_points']))
                u['changed']=sorted(scores)!=sorted(p['id'] for p in u['players'])
                for p in u['players']:
                    pid=p['id']
                    p['actual']=scores.get(pid,(r['players_points'] or {}).get(pid,pts(stats.get(pid,{}).get('stats') or {})))
            entry['done']=True
        for r in matches:
            for pid,a in zip(r['starters'],r['starters_points']):
                # Earlier games only, including position/team for training rows.
                x=meta.get(pid,{})
                pos=position(x)
                if pos in priors and history[pid] and x.get('team') in schedule:
                    target=a if year>=2025 else pts(stats.get(pid,{}).get('stats') or {})
                    inputs=vector(pid,pos,x['team'],schedule)[0]
                    raw=stats.get(pid,{}).get('stats') or {}
                    y=[raw.get(k,0) for k in keys[pos]]
                    components[pos].append((features(inputs,x['team'],schedule,pos),y+[target-pts(dict(zip(keys[pos],y)))]))
                    if year>=2025:legacy[pos].append(inputs[:15]+[a])
                    if pos in skill:training[pos].append(inputs+[target])
        for team in schedule:last_active[team]=set()
        for x in stats.values():rates[position(x)].update(x.get('stats') or {})
        totals=defaultdict(float)
        attempts=defaultdict(float)
        runs=defaultdict(float)
        for pid,x in stats.items():
            team=x['team']
            pos=position(x)
            s=x['stats'] or {}
            if team not in schedule or pos not in priors:continue
            if not (s.get('gp') or s.get('off_snp') or s.get('def_snp') or pts(s)):continue
            last_active[team].add(pid)
            meta[pid]=x
            p=pts(s)
            totals[team,pos]+=p
            attempts[team]+=s.get('pass_att',0)
            runs[team]+=s.get('rush_att',0)
            unit='def' if pos=='IDP' else 'off'
            snaps=s.get(unit+'_snp',0)/max(1,s.get('tm_'+unit+'_snp',0),s.get(unit+'_snp',0))
            stable=p-sum(sc.get(k,0)*s.get(k,0) for k in ['pass_td','rush_td','rec_td','idp_def_td','idp_int','idp_ff','idp_fum_rec','pass_int','fum_lost'])
            history[pid].append([p]+[s.get(k,0) for k in ['rush_att','rec_tgt','pass_att','off_snp','def_snp','rush_rz_att']]+[0,snaps,stable,s.get('rec_air_yd',0)])
        for pid,x in stats.items():
            if meta.get(pid) is x:
                history[pid][-1][7]=min(1,history[pid][-1][2]/max(1,attempts[x['team']]))
        for team,(_,opp,home,g) in schedule.items():
            if not g['home_score'] or not g['away_score']:continue
            margin=int(g['home_score'])-int(g['away_score'])
            scores_for[team].append(int(g["home_score" if home else "away_score"]))
            diff[team].append(margin if home else -margin)
            plays=attempts[team]+runs[team]
            if plays:
                pace[team].append(plays)
                style[team].append(attempts[team]/plays)
            for pos in priors:
                past=offensive[team,pos]
                if past:quality[opp,pos].append(totals[team,pos]-mean(past))
                past.append(totals[team,pos])
                defense[opp,pos].append(totals[team,pos])
                pool[pos].append(totals[team,pos])
assert db and all(d['version']==4 for d in db.values())
output.write_text(json.dumps(dict(sorted(db.items(),key=lambda v:int(v[0]))),allow_nan=False,separators=(',',':')))
