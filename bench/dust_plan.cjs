// Independent Three.js r180 capsule sweep samples. Run from Bob's root.
const T=require('three')
const fs=require('node:fs')
const assert=require('node:assert/strict')
const {spawnSync}=require('node:child_process')
const tmp=fs.mkdtempSync(require('node:path').join(require('node:os').tmpdir(),'bob-plan-'))
const obj=tmp+'/poses.obj'
assert.equal(T.REVISION,'180')
const tuple=v=>'('+v.join(',')+')'
const rad=T.MathUtils.degToRad
const vec=v=>new T.Vector3(...v)
const rows={train:[],eval:[]}
let checks=0, minGap=Infinity, negatives=0
function solve(code,n,fail){
    const args=['eval','--json',...(fail?[]:['--out',obj]),'-']
    const probes=Array.from({length:n},(_,i)=>[0,1].map(j=>'box(1,1,1,at=p['+i+']['+j+'])')).flat()
    const input=code+(fail?'':'\nknots=group('+probes.join(',')+',box(1,1,1,at=(len(p),0,0)))')+'\n'
    const p=spawnSync(process.argv[2],args,{input,encoding:'utf8',timeout:8000})
    assert.ifError(p.error)
    const data=JSON.parse(p.stdout)
    if(fail){
        assert.equal(data.ok,false,code)
        assert.match(data.error,fail)
        negatives++
        return
    }
    assert(data.ok && p.status===0,code+JSON.stringify(data))

    const pts=fs.readFileSync(obj,'utf8').split('\n').filter(s=>s.startsWith('v '))
        .map(s=>vec(s.trim().split(/\s+/).slice(1).map(Number)))
    fs.unlinkSync(obj)
    function center(){
        return pts.splice(0,8).reduce((a,b)=>a.add(b),new T.Vector3()).divideScalar(8).toArray()
    }
    const result=Array.from({length:n},()=>[...center(),...center()])
    assert.equal(center()[0],n,code)
    return result
}
function forward(q,tool=[0,0,0]){
    const root=new T.Bone(), fore=new T.Bone(), wrist=new T.Bone(), tip=new T.Bone()
    root.rotation.set(0,-rad(q[1]),rad(q[0]),'ZYX')
    fore.position.x=4
    fore.rotation.y=-rad(q[2])
    wrist.position.x=3
    wrist.rotation.set(...q.slice(3).map(rad),'ZYX')
    tip.position.copy(vec(tool))
    root.add(fore)
    fore.add(wrist)
    wrist.add(tip)
    root.updateMatrixWorld(true)
    return [root,fore,wrist,tip].map(b=>b.getWorldPosition(new T.Vector3()))
}
function gap(q,center,radius,tool){
    const pts=forward(q,tool)
    return Math.min(...pts.slice(1).map((p,i)=>p.equals(pts[i])?p.distanceTo(center)-radius:new T.Line3(pts[i],p)
        .closestPointToPoint(center,true,new T.Vector3()).distanceTo(center)-radius))
}
function sample(angle,x,z,r,sign,held){
    const a=rad(angle), dx=7*Math.cos(a),dy=7*Math.sin(a)
    const limits=sign>0?'(0,85)':'(-85,0)'
    const goal=tuple([dx,dy,0])
    const center=vec([x,0,z])
    const start='(('+[-angle,0,0]+'),(0,0,0))'
    const obstacle='('+tuple(center.toArray())+','+r+')'
    const code='p=plan6([('+goal+',(0,0,'+angle+'))],4,3,previous='+start+
        ',yaw=(-90,90),pitch='+limits+',elbow=(-20,20),wrist_roll=(-60,60),wrist_pitch=(-60,60),wrist_yaw=(-60,60),max_step=85,radius=0.32,obstacles=['+obstacle+'])'
    const knots=solve(code,3)
    assert(gap([0,0,0,0,0,0],center,r+.32)<0)
    assert(Math.abs(knots[0][0]+angle)<1e-7)
    assert(forward(knots[2])[3].distanceTo(vec([dx,dy,0]))<1e-7)
    assert(knots[1][1]*sign>0)
    for(let i=1;i<knots.length;i++){
        const from=knots[i-1], to=knots[i]
        assert(to.every((v,j)=>Math.abs(v-from[j])<=85+1e-7))
        for(let k=0;k<=128;k++){
            const q=from.map((v,j)=>v+(to[j]-v)*k/128)
            assert(q.slice(3).every(v=>Math.abs(v)<=60+1e-7))
            const d=gap(q,center,r+.32)
            assert(d>0,code)
            minGap=Math.min(minGap,d)
            checks++
        }
    }
    const prompt='Bob code only. Assign p to a plan6 path from '+start+' to '+goal+
        ' at XYZ angles (0,0,'+angle+'). Links 4,3. Yaw ±90, pitch '+limits+
        ', elbow ±20, each wrist axis ±60. Step cap 85 degrees, capsule radius 0.32. Avoid sphere '+obstacle+'.'
    rows[held?'eval':'train'].push(JSON.stringify({messages:[{role:'user',content:prompt},{role:'assistant',content:code}]}))
}
try{
    for(const held of [false,true]) for(const angle of (held?[34,49,62]:[30,40,50,60]))
        for(const x of (held?[3.6,5.3]:[3.2,4,4.8,5.6])) for(const r of [.55,.8,1])
            for(const sign of [-1,1]) sample(angle,x,held?-.12*sign:0,r,sign,held)
    const start='previous=((0,0,0),(0,0,0))'
    const call=(r,options)=>'p=plan6([((7,0,0),'+r+')],4,3,'+start+','+options+')'
    for(const key of ['wrist_roll','wrist_pitch','wrist_yaw']){
        solve(call('(0,0,0)',key+'=(45,-45)'),0,/ordered/)
        solve(call('(0,0,0)',key+'=(5,80)'),0,/start/)
    }
    solve(call('(0,0,0)','obstacles=[((3,1,0),0.9)],radius=0.1'),0,/start/)
    solve(call('(0,0,0)','obstacles=[((3,1,0),0)]'),0,/sphere/)
    solve(call('(0,0,0)','radius=-1'),0,/radius/)
    solve(call('(90,0,0)','wrist_roll=(-30,30)'),0,/route/)
    solve(call('(0,0,0)','tool=(1,0,0),obstacles=[((7.9,0,0),0.1)]'),0,/start/)
    // Only the tool crosses the sphere. Center and end poses stay clear.
    solve('p=plan6([((7.5,0.8660254037844386,0),(0,0,60))],4,3,previous=((0,0,0),(0,0,-60)),tool=(1,0,0),pitch=(0,0),elbow=(0,0),yaw=(0,0),wrist_pitch=(0,0),obstacles=[((8,0,0),0.12)])',0,/route/)
    const wrap=solve('p=plan6([((7,0,0),(0,180,0))],4,3,previous=((0,0,0),(0,175,0)),wrist_pitch=(160,180),max_step=6)',2)
    assert.equal(wrap[1][4],180)
    const rev=solve('p=plan6([((-7,0,0),(0,0,-180))],4,3,previous=((-179,0,0),(0,0,0)),max_step=2)',2)
    assert.equal(rev[1][0],-180)
    const lock=solve(call('(40,90,0)','wrist_roll=(0,10),wrist_yaw=(-50,0)'),2)[1]
    assert(Math.abs(lock[3]-lock[5]-40)<1e-7)
    const hard='p=plan6([((5.6,4.2,0),(0,0,36.87))],4,3,previous=((-36.87,0,0),(0,0,0)),pitch=(-5,5),elbow=(-15,15),yaw=(-90,90),obstacles=[((4,0,0),1)])'
    solve(hard,0,/route/)
    const path='p=plan6([((7,0,0),(75,0,0)),((7,0,0),(145,0,0))],4,3,previous=((0,0,0),(0,-85,-85)),wrist_roll=(-130,100),max_step=110)'
    const planned=solve(path,3)
    assert(Math.abs(planned[1][3]+105)<1e-7)
    assert(Math.abs(planned[2][3]+35)<1e-7)
    console.log(planned)
    fs.mkdirSync('.dust-out',{recursive:true})
    for(const [split,list] of Object.entries(rows)){
        assert.equal(new Set(list).size,list.length)
        fs.writeFileSync('.dust-out/plan-'+split+'.jsonl',list.join('\n')+'\n')
        console.log(split,list.length)
    }
    console.log({checks,minGap,negatives})
} finally {fs.rmSync(tmp,{recursive:true,force:true})}
