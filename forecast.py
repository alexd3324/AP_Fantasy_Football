"""AP 2026. Run from repository root with Python 3.9+ and numpy."""
import csv, json, os, tempfile, subprocess, concurrent.futures as cf
from collections import defaultdict
from datetime import datetime, timezone, timedelta
from zoneinfo import ZoneInfo
from pathlib import Path
import numpy as np

ROOT=Path.cwd()
output=ROOT/'predictions.json'
if not os.getenv('AP_LOCAL'):
    tmp=tempfile.TemporaryDirectory()
    os.chdir(tmp.name)
base='https://api.sleeper.app/'
league=base+'v1/league/1314307626137321472'
query='?season_type=regular'+''.join('&position[]='+p for p in 'QB RB WR TE K DEF DL LB DB'.split())
def fetch(pair):
    name,url=pair
    if not Path(name).exists():
        subprocess.run(['curl','--fail','--retry','2','--max-time','45','-gsSL',url,'-o',name],check=True)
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
db={w:d for w,d in db.items() if d.get('stamp') or d.get('version')==2}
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
        if year==2026 and (w<=14 and str(w) not in db or now<start(w)):
            tasks.append((f'p2026-{w}',base+f'projections/nfl/2026/{w}'+query))
run(tasks)
coords=dict(BAL=(39.28,-76.62),NE=(42.09,-71.26),BUF=(42.77,-78.79),CAR=(35.23,-80.85),CHI=(41.86,-87.62),CIN=(39.10,-84.52),CLE=(41.51,-81.7),DEN=(39.74,-105.02),GB=(44.50,-88.06),JAX=(30.32,-81.64),KC=(39.05,-94.48),MIA=(25.96,-80.24),TEN=(36.17,-86.77),NYG=(40.81,-74.07),NYJ=(40.81,-74.07),PHI=(39.90,-75.17),PIT=(40.45,-80.02),SEA=(47.60,-122.33),SF=(37.40,-121.97),TB=(27.98,-82.50),WAS=(38.91,-76.86))
weather={}
if now<start(last):
    for team,(t,opp,home,g) in games[2026,last].items():
        if not home or team not in coords or g['roof']!='outdoors':continue
        lat,lon=coords[team]
        try:
            fetch((team,f'https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&hourly=wind_speed_10m,precipitation,temperature_2m&wind_speed_unit=mph&temperature_unit=fahrenheit&forecast_days=10'))
            h=read(team)['hourly']
            i=h['time'].index(t.strftime('%Y-%m-%dT%H:00'))
            weather[team]=weather[opp]=[round(float(np.mean(h[k][i:i+3])),1) for k in ['wind_speed_10m','precipitation','temperature_2m']]
        except Exception as exc: print('Weather unavailable',team,exc)
run([(b,league+'/'+b) for b in ['winners_bracket','losers_bracket']])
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
for year,end in [(2023,14),(2024,14),(2025,14),(2026,last)]:
    prior=history if year>2023 else defaultdict(list)
    scores_for=defaultdict(list)
    history,defense,pool,diff,style,pace=[defaultdict(list) for _ in range(6)]
    meta={}
    for w in range(1,end+1):
        done=year<2026 or final(w)
        schedule=games[year,w]
        matches=read(('m' if year==2026 else 'old' if year==2025 else f'm{year}-')+str(w)) if w>=5 else []
        if w>=5 and year==2026 and (w<=14 and str(w) not in db or now<start(w)):
            projections={x['player_id']:x for x in read(f'p2026-{w}')}
            assert len(projections)>500
            baseline={pos:fit(legacy[pos],80) for pos in priors}
            models={pos:fit(training[pos]) for pos in skill}
            rng=np.random.default_rng(year*100+w)
            teams=[]
            sims={}
            for r in matches:
                rid=r['roster_id']
                pair=r['matchup_id'] if w<=14 else next((b+str(m['m']) for b in ['winners_bracket','losers_bracket'] for m in read(b) if m['r']==w-14 and m.get('t1') and m.get('t2') and rid in (m['t1'],m['t2'])),None)
                players=[]
                sim=np.zeros(10000)
                for pid in r['starters']:
                    x=projections.get(pid,{})
                    info=x.get('player') or meta.get(pid,{}).get('player') or {}
                    name=(info.get('first_name','')+' '+info.get('last_name','')).strip() or ('Empty slot' if pid=='0' else pid)
                    pos=position(x) or position(meta.get(pid,{}))
                    team=x.get('team') or meta.get(pid,{}).get('team')
                    opp=schedule.get(team,[None,None])[1]
                    row=dict(id=pid,name=name,pos=pos,team=team,opp=opp,ap=None,sl=None,actual=None)
                    players.append(row)
                    if not pos in priors or not opp or pid=='0':continue
                    v,detail=vector(pid,pos,team,schedule)
                    old_predict,residual=baseline[pos]
                    v1=old_predict(v[:15]) if history[pid] else priors[pos]
                    ap=v1
                    if pos in skill and history[pid]:
                        predict,residual=models[pos]
                        ap=predict(v)
                    if history[pid] and pos in ('RB','WR','TE'):
                        anchor=(detail[0]*detail[5]+3*detail[10])/(detail[5]+3)
                        ap=.6*ap+.4*anchor
                    wx=weather.get(team) if not done else None
                    adjustment=0
                    if wx and pos in ('QB','WR','TE','K'):
                        adjustment=min(.12,max(0,wx[0]-12)*.006+max(0,wx[1]-.5)*.015)
                    if not done and info.get('injury_status') in ('Out','IR','PUP','Suspended'):ap=0
                    if w<=14:row['v1']=rnd(max(0,v1))
                    ap=rnd(max(0,ap*(1-adjustment)))
                    raw=x.get('stats') or {}
                    bench=pts(raw)
                    if raw.get('pass_fd',0)>raw.get('pass_cmp',0):
                        row['fdFlag']=True
                    samples=rng.choice(residual,10000)+ap if ap else np.zeros(10000)
                    sim+=samples
                    row.update(ap=ap,sl=bench if bench or (x.get('stats') or {}).get('gp') else None,detail=detail,wx=wx,cut=rnd(100*adjustment),lo=rnd(np.percentile(samples,10)),hi=rnd(np.percentile(samples,90)))
                full=len(players)==13 and all(p['ap']!=None for p in players)
                if full:sims[rid]=sim
                teams.append(dict(id=rid,pair=pair,players=players))
            for team in teams:
                a=team['id']
                b=next((u['id'] for u in teams if team['pair'] and u['pair']==team['pair'] and u['id']!=a),None)
                if a in sims and b in sims:team['win']=rnd(100*np.mean(sims[a]>sims[b]))
            stamp=datetime.now(timezone.utc)
            if not done:assert stamp<start(w) and len(teams)==12 and sum(p["ap"] is not None for t in teams for p in t["players"])>60
            db[str(w)]=dict(version=2,stamp=None if done else stamp.isoformat(),kick=start(w).isoformat(),teams=teams,done=False)
        if not done:continue
        stats={x['player_id']:x for x in read(f's{year}-{w}')}
        assert len(stats)>500
        if year==2026 and str(w) in db:
            entry=db[str(w)]
            for u in entry['teams']:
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
                    features=vector(pid,pos,x['team'],schedule)[0]
                    if year>=2025:legacy[pos].append(features[:15]+[a])
                    if pos in skill:training[pos].append(features+[target])
        totals=defaultdict(float)
        attempts=defaultdict(float)
        runs=defaultdict(float)
        for pid,x in stats.items():
            team=x['team']
            pos=position(x)
            s=x['stats'] or {}
            if team not in schedule or pos not in priors:continue
            if not (s.get('gp') or s.get('off_snp') or s.get('def_snp') or pts(s)):continue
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
            margin=int(g['home_score'])-int(g['away_score'])
            scores_for[team].append(int(g["home_score" if home else "away_score"]))
            diff[team].append(margin if home else -margin)
            plays=attempts[team]+runs[team]
            if plays:
                pace[team].append(plays)
                style[team].append(attempts[team]/plays)
            for pos in priors:
                defense[opp,pos].append(totals[team,pos])
                pool[pos].append(totals[team,pos])
output.write_text(json.dumps(db,allow_nan=False,separators=(',',':')))
